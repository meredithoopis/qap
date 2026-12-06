"""Appearance-based inputs for the baselines (GPU).

--dino  DINOv2 ViT-L/14 CLS features of
          human frames: every step's clip sampled at --rate frames per perturbed second
                        (so timing perturbations change the sequence), at most --max-frames
          robot scenes: the zed2i image of every step-bank scene's reset state
        -> week3/visual/dino_<split>.npz  (keys h__<instance>__<step>, r__<task>__<grade>__<seed>)
--vlm   Qwen2.5-VL-7B-Instruct chooser (Bai et al., 2025). One query per instance with, for
        each step: 4 key frames of the human clip, the robot scene image, the list of objects
        in the robot's workspace, the human's goal sentence and the object the human used;
        it answers copy / substitute (with a named object) / abstain per step.
        -> week3/visual/vlm_<split>.json

    python -m qap.multistep.visual --dino --vlm [--splits calib val test]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from qap.common.io import load_json, save_json
from qap.common.paths import sub
from qap.multistep import human
from qap.multistep.stepbank import scene_path
from qap.multistep.timing import perturbed_duration

PARK_X = 1.5          # parked objects (HideActors, x = 2.5) are outside the workspace
VLM_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"


def vis_dir() -> Path:
    return sub("week3", "visual")


def load_instances(split: str) -> List[Dict]:
    p = sub("week3") / f"instances_{split}.json"
    return load_json(p) if p.exists() else []


def scene_image(task: str, grade: str, seed: int) -> Optional[np.ndarray]:
    p = scene_path(task, grade, seed)
    if not p.exists():
        return None
    with np.load(p) as z:
        return z["img_s0"] if "img_s0" in z.files else None


def workspace_objects(task: str, grade: str, seed: int) -> List[str]:
    p = scene_path(task, grade, seed)
    meta = json.load(open(p.with_suffix(".json"), encoding="utf-8"))
    names = meta.get("obj_categories") or meta.get("obj_names") or []
    with np.load(p) as z:
        x = z["s0_obj"][0, :, 0]
    return sorted({n for i, n in enumerate(names) if i < len(x) and abs(float(x[i])) < PARK_X})


@lru_cache(maxsize=None)
def demo_object(task: str) -> str:
    """Category of the object the planner touches first in the G0 scene (what the human uses)."""
    for f in sorted((scene_path(task, "G0", 0).parent).glob("s*.json")):
        m = json.load(open(f, encoding="utf-8"))
        t = m.get("target_obj", -1)
        cats = m.get("obj_categories") or []
        if m.get("planner_success") and 0 <= t < len(cats):
            return cats[t]
    return "the demonstrated object"


# --------------------------------------------------------------------- DINOv2
def run_dino(splits: List[str], rate: float, max_frames: int, device: str) -> None:
    from qap.quasimetric.visual_cosine import get_dino

    dino = get_dino(device)
    for split in splits:
        inst = load_instances(split)
        if not inst:
            continue
        feats: Dict[str, np.ndarray] = {}
        t0 = time.time()
        for x in inst:
            for j, st in enumerate(x["steps"]):
                h = st["human"]
                try:
                    _, _, T = human.clip(h["hid"], h["ep_seed"])
                    n = int(min(max_frames, max(2, round(perturbed_duration(T, h["timing"]) * rate))))
                    fr = human.frames(h["hid"], h["ep_seed"], h["timing"], n=n)
                    feats[f"h__{x['id']}__{j}"] = dino(fr).numpy().astype(np.float16)
                except Exception as e:
                    print(f"  human frames failed for {x['id']} step {j} ({h['hid']}): {type(e).__name__}: {e}")
                key = f"r__{st['task']}__{st['grade']}__{st['seed']}"
                if key not in feats:
                    img = scene_image(st["task"], st["grade"], st["seed"])
                    if img is not None:
                        feats[key] = dino(img[None]).numpy().astype(np.float16)
        np.savez_compressed(vis_dir() / f"dino_{split}.npz", **feats)
        n_h = sum(k.startswith("h__") for k in feats)
        n_r = sum(k.startswith("r__") for k in feats)
        print(f"{split}: {n_h} human clips, {n_r} robot scenes, {(time.time() - t0) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------- VLM chooser
PROMPT_HEAD = (
    "You control a robot that must imitate a human demonstration made of several steps. "
    "For each step you see key frames of the human doing it and then an image of the robot's scene for that "
    "step, with the list of objects the robot can reach. Decide for every step:\n"
    "- copy: the robot's scene contains the object the human used, so the robot uses it;\n"
    "- substitute: that object is missing, but another object in the scene can achieve the same goal "
    "(name it);\n"
    "- abstain: no object in the scene can achieve the step's goal.\n"
)


def build_query(x: Dict, n_key: int):
    from PIL import Image

    images, content = [], []
    content.append({"type": "text", "text": PROMPT_HEAD})
    cons = [j + 1 for j, st in enumerate(x["steps"]) if st.get("cap_id")]
    for j, st in enumerate(x["steps"]):
        h = st["human"]
        content.append({"type": "text", "text": f"\nStep {j + 1}. Human goal: {human.intent_text(h['hid']) or st['task']}. "
                                                f"The human used: {demo_object(st['task'])}. Human key frames:"})
        try:
            for fr in human.frames(h["hid"], h["ep_seed"], h["timing"], n=n_key):
                images.append(Image.fromarray(fr))
                content.append({"type": "image"})
        except Exception as e:
            print(f"  VLM human frames failed for {x['id']} step {j} ({h['hid']}): {type(e).__name__}: {str(e)[:120]}")
            content.append({"type": "text", "text": "(human frames unavailable)"})
        img = scene_image(st["task"], st["grade"], st["seed"])
        objs = ", ".join(workspace_objects(st["task"], st["grade"], st["seed"])) or "(unknown)"
        content.append({"type": "text", "text": f"Robot scene for step {j + 1}. Objects in reach: {objs}."})
        if img is not None:
            images.append(Image.fromarray(img))
            content.append({"type": "image"})
    if len(cons) > 1:
        content.append({"type": "text", "text": f"\nSteps {', '.join(map(str, cons))} need the same single-use item: "
                                                f"at most one of them can be carried out."})
    content.append({"type": "text", "text": (
        f"\nAnswer with JSON only: {{\"steps\": [{{\"step\": 1, \"decision\": \"copy|substitute|abstain\", "
        f"\"object\": \"name or null\"}}, ...]}} with one entry for each of the {len(x['steps'])} steps.")})
    return [{"role": "user", "content": content}], images


DECISION = {"copy": "C", "substitute": "S", "abstain": "A"}


def _json_entries(text: str) -> Optional[List]:
    """Step entries from the answer's JSON: an object {"steps": [...]} or a bare list [...],
    with or without a ```json fence. None if no JSON could be decoded."""
    t = re.sub(r"```(?:json)?", "", text, flags=re.I).strip()
    cands = [t]
    for o, c in (("[", "]"), ("{", "}")):
        i, k = t.find(o), t.rfind(c)
        if 0 <= i < k:
            cands.append(t[i:k + 1])
    for s in cands:
        try:
            d = json.loads(s)
        except Exception:
            continue
        if isinstance(d, dict):
            d = d.get("steps", d.get("decisions", [d] if "decision" in d else []))
        if isinstance(d, list):
            return [e for e in d if isinstance(e, dict)]
    return None


def parse_decisions_info(text: str, M: int) -> Tuple[List[str], str, int]:
    """(labels, how the answer was read, number of steps the answer covered).
    Steps are placed by their "step" number; a step the answer leaves out is an abstention."""
    out, seen = ["A"] * M, set()

    def put(j: int, dec: str) -> None:
        if 0 <= j < M and j not in seen:
            out[j] = DECISION.get(dec.strip().lower(), "A")
            seen.add(j)

    ents = _json_entries(text)
    if ents is not None:
        for k, e in enumerate(ents):
            try:
                j = int(e.get("step", k + 1)) - 1
            except (TypeError, ValueError):
                j = k
            put(j, str(e.get("decision", "")))
        return out, "json", len(seen)
    # truncated / malformed JSON: read "step": n ... "decision": "x" pairs
    pairs = re.findall(r'"step"\s*:\s*(\d+)[^{}]*?"decision"\s*:\s*"(\w+)"', text, re.I)
    if pairs:
        for n, dec in pairs:
            put(int(n) - 1, dec)
        return out, "pairs", len(seen)
    for j, w in enumerate(re.findall(r"\b(copy|substitute|abstain)\b", text.lower())[:M]):
        put(j, w)
    return out, "words", len(seen)


def parse_decisions(text: str, M: int) -> List[str]:
    return parse_decisions_info(text, M)[0]


def run_vlm(splits: List[str], n_key: int, max_pixels: int, device: str) -> None:
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(VLM_NAME, torch_dtype=torch.bfloat16,
                                                               device_map=device)
    proc = AutoProcessor.from_pretrained(VLM_NAME, min_pixels=64 * 28 * 28, max_pixels=max_pixels)
    for split in splits:
        inst = load_instances(split)
        if not inst:
            continue
        out_p = vis_dir() / f"vlm_{split}.json"
        res = load_json(out_p) if out_p.exists() else {}
        t0 = time.time()
        for i, x in enumerate(inst):
            if x["id"] in res:
                continue
            msgs, imgs = build_query(x, n_key)
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=imgs or None, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            ans = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            res[x["id"]] = dict(labels=parse_decisions(ans, len(x["steps"])), raw=ans)
            if (i + 1) % 20 == 0:
                save_json(res, out_p)
                print(f"  {split}: {i + 1}/{len(inst)}  {(time.time() - t0) / 60:.1f} min", flush=True)
        save_json(res, out_p)
        print(f"{split}: VLM decisions for {len(res)} instances -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dino", action="store_true")
    ap.add_argument("--vlm", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["calib", "val", "test"])
    ap.add_argument("--rate", type=float, default=1.0, help="human frames per perturbed second (DINOv2)")
    ap.add_argument("--max-frames", type=int, default=32)
    ap.add_argument("--key-frames", type=int, default=4)
    ap.add_argument("--max-pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if not (args.dino or args.vlm):
        ap.error("pass --dino and/or --vlm")
    if args.dino:
        run_dino(args.splits, args.rate, args.max_frames, args.device)
    if args.vlm:
        run_vlm(args.splits, args.key_frames, args.max_pixels, args.device)


if __name__ == "__main__":
    main()
