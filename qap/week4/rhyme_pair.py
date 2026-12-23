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

Usage (from the repository root, XSkill on PYTHONPATH, after XSkill stage 1):

    python -m qap.week4.rhyme_pair [--procs 15] -- <stage-2 hydra overrides>

Output (`--out`, default week4/baselines/ig_rhyme/pairs/):
    library.pt          human clip embeddings (N, 30, 256) float16 + their task / episode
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
from pathlib import Path
from typing import Dict, List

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
    """Frames of one sim episode: n_chunks equal chunks, n_frames spread evenly over each."""

    def __init__(self, ds, episodes, cam_key: str, size, n_chunks: int, n_frames: int):
        self.ds, self.episodes, self.key = ds, episodes, cam_key
        self.size, self.c, self.f = tuple(size), n_chunks, n_frames

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, i):
        ep, s, e = self.episodes[i]
        b = np.linspace(s, e + 1, self.c + 1)
        rows = np.concatenate([np.linspace(b[j], max(b[j], b[j + 1] - 1), self.f).round().astype(int)
                               for j in range(self.c)])
        import cv2
        frames = []
        for r in rows:   # as LeRobotSimDataset prepares skill frames without augmentation
            t = torch.as_tensor(self.ds[int(r)][self.key])
            if t.dim() == 4:
                t = t[0]
            img = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)          # CHW [0,1] -> HWC uint8
            img = cv2.resize(img, (self.size[1], self.size[0]), interpolation=cv2.INTER_LINEAR)
            frames.append(torch.from_numpy(img).permute(2, 0, 1).float() / 255.0)
        x = torch.stack(frames)
        return ep, x.reshape(self.c, self.f, *x.shape[1:])


def _episodes(ds) -> List[tuple]:
    col = np.fromiter((int(e) for e in ds.hf_dataset["episode_index"]), dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, col[1:] != col[:-1]])
    ends = np.r_[starts[1:] - 1, len(col) - 1]
    return [(int(col[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="output dir (default week4/baselines/ig_rhyme/pairs)")
    ap.add_argument("--procs", type=int, default=8, help="data-loader workers (video decoding)")
    ap.add_argument("--chunks", type=int, default=4, help="RHyME NUM_CHOPS")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("overrides", nargs="*", help="stage-2 hydra overrides (after --)")
    args = ap.parse_args()

    from hydra import compose, initialize_config_dir
    from torchvision import transforms
    from examples.baselines.xskill.scripts.stage2_skill_transfer import (
        _extract_traj_representation, _load_xskill_model, build_paired_dataset)

    with initialize_config_dir(config_dir=str(REPO_ROOT / "examples/baselines/xskill/config"),
                               version_base=None):
        cfg = compose(config_name="stage2_skill_transfer", overrides=list(args.overrides))
    out = Path(args.out) if args.out else sub("week4", "baselines", "ig_rhyme", "pairs")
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
    lib_p = out / "library.pt"
    if lib_p.exists():
        L = torch.load(str(lib_p))
        print(f"library: {len(L['task'])} clips (cached)", flush=True)
    else:
        hd = paired.human_dataset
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
    lib = L["emb"].to(dev)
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
            _EpisodeChunks(ds, eps_, cam_key, cfg.image_size, args.chunks, snap),
            batch_size=None, shuffle=False, num_workers=args.procs)
        table: Dict[str, Dict[str, torch.Tensor]] = {}
        hits = n = 0
        for ep, x in dl:
            e = embed(x)                                   # (chunks, snap, D)
            jt = ot_distances(e, lib, args.eps, args.iters).argmin(dim=1)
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
            "chunks_per_episode": args.chunks, "frames_per_chunk": snap, "sinkhorn": [args.eps, args.iters]}
    save_json(summ, out / "summary.json")
    print(f"rhyme_pair: {summ['episodes']} episodes in {summ['repos']} repos, library {summ['library_clips']} "
          f"clips; same-task retrieval {summ['same_task_rate']:.3f} (chance {summ['chance_rate']:.3f}); "
          f"{(time.time() - t0) / 60:.0f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
