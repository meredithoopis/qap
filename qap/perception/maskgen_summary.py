"""Which prompted objects IG's maskgen found, per human dataset (standard library only: runs on
the login node with any python3).

mask_gen_whole.py grounds the prompts on the FIRST frame (GroundingDINO) and tracks them with
SAM 2, so an object missed there has no mask in the whole episode. For every dataset this prints
the share of its episodes in which each label was grounded, next to the prompts.

    python3 qap/perception/maskgen_summary.py <maskgen_raw> observation.images.cam2 [human_H46 ...]
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

OBJECT_LIST = (Path(__file__).resolve().parents[2] / "examples" / "baselines" / "lerobot_dataset" / "maskgen"
               / "object_list_all.json")


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    root, key, hids = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    prompts = json.load(open(OBJECT_LIST, encoding="utf-8")).get("human", {})
    hids = hids or sorted(p.name for p in root.glob("human_H*"))
    for hid in hids:
        files = sorted(root.glob(f"{hid}/episode_*/{key}/episode_*.jsonl"))
        found = collections.Counter()
        for f in files:
            labels = set()
            for line in open(f, encoding="utf-8"):
                if line.strip():
                    labels.add(json.loads(line)["label"])
            found.update(labels)
        print(f"{hid}: {len(files)} episodes; prompts: {prompts.get(hid.replace('human_', ''), '?')}")
        for lab, n in found.most_common():
            print(f"    {lab:<36} grounded in {n:3d} / {len(files)} episodes ({n / max(len(files), 1):.0%})")


if __name__ == "__main__":
    main()
