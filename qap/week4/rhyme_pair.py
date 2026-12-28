"""RHyME's automatic pairing on IG's training data (retrieval + imagined demonstrations).

RHyME (Kedia et al., "One-Shot Imitation under Mismatched Execution") trains the XSkill-style
policy on robot data whose conditioning comes from *retrieved* demonstrator segments instead of
task-labelled pairs. Its pipeline (portal-cornell/rhyme, scripts/automatic_pairing.sh):

  1. embed every frame of the robot episodes and of the demonstrator clips with the frozen
     stage-1 encoder;
  2. cut each robot episode into NUM_CHOPS = 4 equal chunks;
  3. for each chunk, retrieve the demonstrator clip with the smallest OT distance (cost
     1 - cosine, SwAV-style Sinkhorn with eps 0.05 and 3 iterations, distance sum(plan * cost));
  4. stitch the retrieved clips in chunk order: the episode's "imagined" demonstration;
  5. train the policy on a hybrid dataset: a paired_percent (0.5) share of episodes is
     conditioned on its imagined demonstration, the rest on the robot episode itself.

Here steps 1-4 run on IG's 45-task training corpus with OUR XSkill stage-1 encoder, and step 5
is IG's XSkill stage 2 with `rhyme_pairs=<this output>` (see stage2_skill_transfer.py).
Retrieval never sees task labels; the share of chunks that retrieve a clip of the episode's own
task is logged as a diagnostic only.

Frames are embedded the way IG's stage 2 embeds a human clip: 30 frames spread evenly over the
clip (one robot chunk), resized to the stage-2 image size, IG's centre-crop + normalise pipeline,
sliding windows of slide+1 frames, last window repeated.

Frame size: IG trains the encoder (stage 1) on frames resized to 144 x 144 and cropped to 112, but stage 2
and the evaluator resize to 224 x 224 before the same 112 crop, so the encoder sees the central half of the
image, enlarged. With --retrieval-size 144 the retrieval alone uses embeddings at the encoder's own size;
the conditioning that is written stays at the stage-2 size, as the policy sees it at test time.
--probe compares both sizes on 4 episodes of every L0 repo (minutes) and writes no pairs.

Usage (from the repository root, XSkill on PYTHONPATH, after XSkill stage 1):

    python -m qap.week4.rhyme_pair [--procs 15] [--retrieval-size 144] [--probe] -- <stage-2 hydra overrides>

Output (`--out`, default week4/baselines/ig_rhyme/pairs/):
    library.pt          human clip embeddings (N, 30, 256) float16 + their task / episode
    library_r<size>.pth the same at --retrieval-size (not .pt: stage 2 reads every other *.pt here as pairs)
    <repo>.pt           {"repo::episode": {"imagined": (120, 256), "own": (120, 256)} float16}
    <repo>.json         retrieval diagnostics of that repo
    summary.json        totals, same-task retrieval rate overall and per sim task
Resumable: a repo whose .pt exists is skipped.
"""
from __future__ import annotations

import argparse
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qap.common.io import load_json, save_json
from qap.common.paths import REPO_ROOT, sub


def sinkhorn_plan(scores: torch.Tensor, eps: float = 0.05, iters: int = 3) -> torch.Tensor:
    """RHyME's `distributed_sinkhorn` (from SwAV) on (B, n, m) scores; rows sum to 1."""
    q = torch.exp((scores - scores.amax(dim=(-2, -1), keepdim=True)) / eps)
    q = q / q.sum(dim=(-2, -1), keepdim=True)
    n, m = q.shape[-2:]
    for _ in range(iters):
        q = q / q.sum(dim=-2, keepdim=True) / m
        q = q / q.sum(dim=-1, keepdim=True) / n
    return q * n


def ot_distances(chunks: torch.Tensor, lib: torch.Tensor, eps: float, iters: int,
                 block: int = 1024) -> torch.Tensor:
    """OT distance of every chunk (C, n, D) to every library clip (N, m, D) -> (C, N)."""
    a = F.normalize(chunks.float(), dim=-1)
    out = []
    for s in range(0, lib.shape[0], block):
        b = F.normalize(lib[s:s + block].float(), dim=-1)
        cos = torch.einsum("cid,njd->cnij", a, b)          # (C, Nb, n, m)
        cost = 1.0 - cos
        plan = sinkhorn_plan(cos, eps, iters)              # RHyME passes 1 - cost
        out.append((plan * cost).sum(dim=(-2, -1)))
    return torch.cat(out, dim=1)


class _HumanClips(torch.utils.data.Dataset):
    def __init__(self, human_dataset, items, snap_frames: int):
        self.hd, self.items, self.snap = human_dataset, items, snap_frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from examples.baselines.xskill.scripts.stage2_skill_transfer import PairedToStage2Adapter, _fit_horizon
        task, ep = self.items[i]
        random.seed(f"{task}:{ep}")                        # IG's frame jitter, fixed per clip
        v = self.hd._get_target_item(task, episode_idx=ep)["video"]
        x = _fit_horizon(PairedToStage2Adapter._to_tchw_float01(v), self.snap)
        return i, torch.from_numpy(np.ascontiguousarray(x)).float()


class _EpisodeChunks(torch.utils.data.Dataset):
    """Frames of one sim episode: n_chunks equal chunks, n_frames spread evenly over each; one tensor per size."""

    def __init__(self, ds, episodes, cam_key: str, sizes, n_chunks: int, n_frames: int):
        self.ds, self.episodes, self.key = ds, episodes, cam_key
        self.sizes, self.c, self.f = [tuple(s) for s in sizes], n_chunks, n_frames

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, i):
        ep, s, e = self.episodes[i]
        b = np.linspace(s, e + 1, self.c + 1)
        rows = np.concatenate([np.linspace(b[j], max(b[j], b[j + 1] - 1), self.f).round().astype(int)
                               for j in range(self.c)])
        import cv2
        frames = [[] for _ in self.sizes]
        for r in rows:   # as LeRobotSimDataset prepares skill frames without augmentation
            t = torch.as_tensor(self.ds[int(r)][self.key])
            if t.dim() == 4:
                t = t[0]
            img = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)          # CHW [0,1] -> HWC uint8
            for k, (h, w) in enumerate(self.sizes):
                im = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
                frames[k].append(torch.from_numpy(im).permute(2, 0, 1).float() / 255.0)
        xs = [torch.stack(f) for f in frames]
        return ep, [x.reshape(self.c, self.f, *x.shape[1:]) for x in xs]


def _episodes(ds) -> List[tuple]:
    col = np.fromiter((int(e) for e in ds.hf_dataset["episode_index"]), dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, col[1:] != col[:-1]])
    ends = np.r_[starts[1:] - 1, len(col) - 1]
    return [(int(col[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def retrieval_test(name: str, q, qt: List[str], lib, lt: List[str], eps: float, iters: int,
                   qid: Optional[list] = None, lid: Optional[list] = None) -> None:
    """Share of queries whose nearest clip has the query's task (clips with the query's own id are skipped)."""
    pick = []
    for i in range(0, len(q), 16):
        d = ot_distances(q[i:i + 16], lib, eps, iters)
        if qid is not None:
            for r in range(len(d)):
                d[r, [j for j, x in enumerate(lid) if x == qid[i + r]]] = float("inf")
        pick += d.argmin(1).tolist()
    n = Counter(lt)
    same = np.mean([lt[p] == t for p, t in zip(pick, qt)])
    chance = np.mean([n[t] / len(lt) for t in qt])
    print(f"  {name:34s} same task {same:.3f} (chance {chance:.3f}), {len(set(pick))} different clips picked, "
          f"top clip {Counter(pick).most_common(1)[0][1] / len(pick):.2f}", flush=True)


def probe(paired, libs: List[Dict], sizes, embed, args, cam_key: str, snap: int) -> None:
    """Retrieval at every size on a few episodes: is the encoder, the domain gap or the frame size to blame?"""
    robot = [[] for _ in sizes]
    task, ep_id = [], []
    for ds in paired.sim_dataset.lerobot_dataset.datasets:
        if not str(ds.repo_id).split("/")[-1].startswith("L0_"):
            continue
        dl = torch.utils.data.DataLoader(_EpisodeChunks(ds, _episodes(ds)[:4], cam_key, sizes, args.chunks, snap),
                                         batch_size=None, shuffle=False, num_workers=min(4, args.procs))
        for ep, xs in dl:
            for k, x in enumerate(xs):
                robot[k].append(embed(x))
            task += [paired.task_mapper.get_human_task_from_sim(ds.repo_id)] * args.chunks
            ep_id += [f"{ds.repo_id}::{int(ep)}"] * args.chunks
    if not task:
        raise SystemExit("no L0 repo in the sim training data")
    for k, size in enumerate(sizes):
        L, R = libs[k], torch.cat(robot[k]).float()
        H = L["emb"].to(R.device).float()
        s = torch.randperm(len(H), generator=torch.Generator().manual_seed(0))[:360].tolist()
        kw = dict(eps=args.eps, iters=args.iters)
        print(f"\nframes {size[0]} x {size[1]}, cropped to 112 ({len(R)} robot chunks, {len(H)} human clips)", flush=True)
        retrieval_test("human -> other human clips", H[s], [L["task"][i] for i in s], H, L["task"], qid=s,
                       lid=list(range(len(H))), **kw)
        retrieval_test("robot -> other robot episodes", R, task, R, task, qid=ep_id, lid=ep_id, **kw)
        retrieval_test("robot -> human (as RHyME)", R, task, H, L["task"], **kw)
        retrieval_test("robot -> human, domain means removed", R - R.mean((0, 1)), task, H - H.mean((0, 1)), L["task"], **kw)
        h, r = (F.normalize(x.mean(1), dim=-1) for x in (H, R))
        print(f"  mean cosine: human-human {(h @ h.T).mean():.3f}, robot-robot {(r @ r.T).mean():.3f}, "
              f"robot-human {(r @ h.T).mean():.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="output dir (default week4/baselines/ig_rhyme/pairs)")
    ap.add_argument("--procs", type=int, default=8, help="data-loader workers (video decoding)")
    ap.add_argument("--chunks", type=int, default=4, help="RHyME NUM_CHOPS")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--retrieval-size", type=int, default=None, help="frame size for the retrieval (default: stage 2's)")
    ap.add_argument("--probe", action="store_true", help="compare retrieval at both sizes, write no pairs")
    ap.add_argument("overrides", nargs="*", help="stage-2 hydra overrides (after --)")
    args = ap.parse_args()

    from hydra import compose, initialize_config_dir
    from torchvision import transforms
    from examples.baselines.xskill.scripts.stage2_skill_transfer import (
        _extract_traj_representation, _load_xskill_model, build_paired_dataset)

    with initialize_config_dir(config_dir=str(REPO_ROOT / "examples/baselines/xskill/config"),
                               version_base=None):
        cfg = compose(config_name="stage2_skill_transfer", overrides=list(args.overrides))
        rsize = args.retrieval_size
        cfg_r = compose(config_name="stage2_skill_transfer", overrides=[*args.overrides, f"image_size=[{rsize},{rsize}]"]) \
            if rsize else None
    out = Path(args.out) if args.out else sub("week4", "baselines", "ig_rhyme", "pairs" + (f"_r{rsize}" if rsize else ""))
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snap = int(cfg.get("snap_frames", 10))
    t0 = time.time()

    paired, _ = build_paired_dataset(cfg)
    model = _load_xskill_model(cfg, dev)
    pipe = nn.Sequential(transforms.CenterCrop((112, 112)),
                         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])).to(dev)

    def embed(x: torch.Tensor) -> torch.Tensor:          # (B, T, C, H, W) -> (B, T, D)
        with torch.no_grad():
            return _extract_traj_representation(model, x.to(dev), pipe)

    # 1. human library: every training clip of every mapped human task
    def library(lib_p: Path, hd) -> Dict:
        if lib_p.exists():
            L = torch.load(str(lib_p))
            print(f"library: {len(L['task'])} clips (cached)", flush=True)
            return L
        items = [(t, ep) for t in sorted(hd.task_to_repos) for ep in range(int(hd.task_to_repos[t][0]["num_episodes"]))]
        print(f"library: embedding {len(items)} human clips of {len(hd.task_to_repos)} tasks", flush=True)
        emb = [None] * len(items)
        dl = torch.utils.data.DataLoader(_HumanClips(hd, items, snap), batch_size=None, shuffle=False,
                                         num_workers=args.procs)
        for k, (i, x) in enumerate(dl):
            emb[i] = embed(x[None])[0].half().cpu()
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(items)} clips, {(time.time() - t0) / 60:.0f} min", flush=True)
        L = {"emb": torch.stack(emb), "task": [t for t, _ in items], "episode": [e for _, e in items]}
        torch.save(L, str(lib_p))
        return L

    sizes = [tuple(cfg.image_size)]
    L = library(out / "library.pt", paired.human_dataset)
    lib = lib_r = L["emb"].to(dev)
    libs = [L]
    if rsize:
        sizes.append((rsize, rsize))
        libs.append(library(out / f"library_r{rsize}.pth", build_paired_dataset(cfg_r)[0].human_dataset))
        assert libs[1]["task"] == L["task"] and libs[1]["episode"] == L["episode"]
        lib_r = libs[1]["emb"].to(dev)
    if args.probe:
        probe(paired, libs, sizes, embed, args, f"observation.images.{list(cfg.cameras)[0]}", snap)
        return
    lib_task = np.array(L["task"])

    # 2-4. per sim repo: embed the episode chunks, retrieve, stitch
    cam_key = f"observation.images.{list(cfg.cameras)[0]}"
    lds = paired.sim_dataset.lerobot_dataset
    mapper = paired.task_mapper
    for ds in lds.datasets:
        repo = ds.repo_id
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", repo)
        if (out / f"{safe}.pt").exists():
            continue
        own_task = mapper.get_human_task_from_sim(repo)
        eps_ = _episodes(ds)
        dl = torch.utils.data.DataLoader(
            _EpisodeChunks(ds, eps_, cam_key, sizes, args.chunks, snap),
            batch_size=None, shuffle=False, num_workers=args.procs)
        table: Dict[str, Dict[str, torch.Tensor]] = {}
        hits = n = 0
        for ep, xs in dl:
            e = embed(xs[0])                               # (chunks, snap, D)
            jt = ot_distances(embed(xs[1]) if rsize else e, lib_r, args.eps, args.iters).argmin(dim=1)
            j = jt.cpu().numpy()
            table[f"{repo}::{int(ep)}"] = {"imagined": lib[jt].reshape(-1, lib.shape[-1]).half().cpu(),
                                           "own": e.reshape(-1, e.shape[-1]).half().cpu()}
            hits += int((lib_task[j] == own_task).sum())
            n += len(j)
        torch.save(table, str(out / f"{safe}.pt"))
        save_json({"repo": repo, "human_task": own_task, "episodes": len(table), "chunks": n,
                   "same_task_retrievals": hits}, out / f"{safe}.json")
        print(f"  {repo}: {len(table)} episodes, same-task retrievals {hits}/{n}, "
              f"{(time.time() - t0) / 60:.0f} min", flush=True)

    # summary over all repos
    per = [load_json(p) for p in sorted(out.glob("*.json")) if p.name != "summary.json"]
    tot_n = sum(r["chunks"] for r in per)
    tot_h = sum(r["same_task_retrievals"] for r in per)
    summ = {"repos": len(per), "episodes": sum(r["episodes"] for r in per), "chunks": tot_n,
            "library_clips": int(lib.shape[0]), "library_tasks": int(len(set(L["task"]))),
            "same_task_rate": tot_h / tot_n if tot_n else None,
            "chance_rate": float(np.mean([np.mean(lib_task == r["human_task"]) for r in per])) if per else None,
            "per_repo": {r["repo"]: r["same_task_retrievals"] / r["chunks"] for r in per if r["chunks"]},
            "chunks_per_episode": args.chunks, "frames_per_chunk": snap, "retrieval_size": sizes[-1][0],
            "sinkhorn": [args.eps, args.iters]}
    save_json(summ, out / "summary.json")
    print(f"rhyme_pair: {summ['episodes']} episodes in {summ['repos']} repos, library {summ['library_clips']} "
          f"clips; same-task retrieval {summ['same_task_rate']:.3f} (chance {summ['chance_rate']:.3f}); "
          f"{(time.time() - t0) / 60:.0f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
