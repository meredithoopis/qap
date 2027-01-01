# Multi-object pilot: PutBox with two boxes

**Question.** Can the current distance model choose between several objects, where a simple "is it in reach?" rule
cannot? Nothing is trained. PutBox is a calibration task, so no test task is used up.

**Status: static checks, and a scoring test on made-up data. No simulator run yet.**

## The scene

The demonstrated hinged box and the substitute plastic box stand side by side, both in reach. Each is open or shut.

| hinged box | plastic box | right answer |
|---|---|---|
| open | open | copy |
| open | shut | copy |
| shut | open | substitute |
| shut | shut | abstain |

- **Shut means locked** (lid held, tray fixed), so a shut box is physically unusable. A lid that could be opened
  would make "abstain" arguable. Say "locked" in the paper.
- **Success is strict:** food released, inside the walls, below the rim. IG's own check accepts food lying on a lid.
- **Positions swap** with every seed, so position gives no hint.
- **One planner program for both boxes**, with IG's grasp and release poses.
- **Goal states of a box come from other seeds where that box is open**, so they never tell whether it is usable.

## Run

Commit and push, then pull on the server. One job at a time, read each log before the next.

```bash
sbatch -J pilot_look --export=ALL,STAGE=look qap/scripts/pilot.sbatch
```

It measures the boxes, tries up to 8 layouts with the planner, keeps the best one and draws every condition in
`qap_runs/pilot/scenes.png`. Without a free GPU add `--gres=none`: the same numbers, no pictures.
**Go on only if** it ends with `layout ... -> .../layout.json`, no line says `UNEXPECTED`, and the pictures look right.

```bash
sbatch -J pilot_record --gres=none --export=ALL,STAGE=record qap/scripts/pilot.sbatch
```

128 scenes: one attempt per box and 4 play episodes each. Needs no GPU. If some scenes fail, submit it again:
finished scenes are skipped. After changing the layout, move `qap_runs/pilot/scenes` away first.

```bash
sbatch -J pilot_score --export=ALL,STAGE=score qap/scripts/pilot.sbatch
```

Results: the log and `qap_runs/pilot/RESULTS.md`.

## Read

1. **Planner agreement**: are the scenes what they should be?
2. **AUC per box**: does the model price a shut box higher than an open one? 0.5 = it cannot see the lid, 1 = always.
   This part uses no threshold, so it is the clearest sign.
3. **Decisions** on 20 test seeds (80 scenes). The first 12 seeds set tau and lambda. Intervals resample seeds.
4. **Verdict**, with limits fixed before the first run: planner agrees in at least 90%, reach rule at most 0.50,
   QAP above the rule (interval above 0), and QAP at least 0.70.

| outcome | next |
|---|---|
| all four pass | extend to `PlaceBookBookcase` and `PlaceFoodScale` |
| AUC high, decisions poor | the thresholds are the problem, not the model |
| AUC near 0.5 | the frozen model does not see the lid: try more play per scene, else report the limit |

## Limits

- One task and two boxes: a go / no-go test, not a result for the paper.
- The goal states come from the planner (oracle intent), as in the main QAP row. The human clip is not used.
- A rule that is told what a shut lid means solves these scenes; it is listed as a reference. The claim is that QAP
  needs no such hand-written rule.
- The right arm is turned aside so that two boxes fit.
