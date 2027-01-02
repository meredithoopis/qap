# Multi-object pilot: PutBox with two boxes

**Question.** Can the current distance model choose between several objects, where a simple "is it in reach?" rule
cannot? Nothing is trained. PutBox is a calibration task, so no test task is used up.

**Status: run once (2027-01-02). Verdict NOT YET: three of four limits passed, QAP macro-F1 is 0.428 (limit 0.70).**
Every stage needs a GPU, because SAPIEN cannot load the robot without a rendering device.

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
- **One planner program for both boxes.** The release over the hinged box is tuned by `look` (both boxes open, seeds
  that are never recorded) and then the same in all four cases.
- **Goal states of a box come from other seeds where that box is open**, so they never tell whether it is usable.

## Run

Commit and push, then pull on the server. One job at a time, read each log before the next.

```bash
sbatch -J pilot_look --export=ALL,STAGE=look qap/scripts/pilot.sbatch
```

It (1) tries up to 8 layouts, (2) tunes the release over the open hinged box, and (3) checks every case with 12 new
attempts per box and draws them in `qap_runs/pilot/scenes.png`. It stops without a layout if any case is right less
than 90% of the time.
**Go on only if** it ends with `OK: every case is right ...` and the pictures look right.

```bash
sbatch -J pilot_record --export=ALL,STAGE=record qap/scripts/pilot.sbatch
```

128 scenes: one attempt per box and 4 play episodes each. If some scenes fail, submit it again:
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

## First result (20 test seeds)

- The scenes are right: the planner agrees with the intended answer in 100%.
- QAP 0.428 [0.364, 0.499], reach rule 0.222: better, but not good.
- AUC (graph / direct): plastic box 0.87 / 1.00, hinged box 0.55 / 0.52. The model tells a shut plastic box from an
  open one, but not a shut hinged box.
- tau came out infinite, because at least 10% of the feasible calibration steps had no path in the graph. So QAP could
  hardly ever abstain (1 of 20 when both boxes were shut).
- **A flaw in the scene:** the state says that the tray cannot move, but nothing in it says that the lid is locked.
  To the model, a shut lid may simply be a lid that can be opened.

To see which features the model reacts to (exploratory, a few minutes, reads the recorded scenes only):

```bash
sbatch -J pilot_why --export=ALL,STAGE=why qap/scripts/pilot.sbatch
```

Results: the log and `qap_runs/pilot/WHY.md`. Any changed scene needs new seeds and limits fixed before it runs, and the
first result stays on record.

What it showed (2027-01-02, 64 shut/open pairs per box):

- **Lid: ignored.** Giving the shut scene the open lid's features leaves the price the same (AUC 0.50 direct, 0.52
  graph). Even the real open scene is hardly cheaper (0.54).
- **Tray: mostly the "cannot move" flag.** Changing only that flag cuts the median price from 15158 to 3568 (direct).
  Moving only the tray to its open place raises it to 25289. With the flag equal, the place still matters somewhat
  (3568 to 2235).
- **Not the thresholds.** The best tau and lambda picked on the test seeds themselves reach at most 0.492.

**Decision: this pilot is not extended to test tasks.** QAP's lead over the reach rule (0.428 vs 0.222) comes mostly
from that flag, so it is not evidence that QAP understands which box is usable. It is not proof of the opposite either:
one task, two boxes, one kind of unusable object (a shut lid), and a lock that the state does not show.

## Does the model know the robot's reach?

**Why.** Every abstain scene of IG-Sub parks the substitute 2.5 m away, so a reach rule nearly copies the labels (0.987
against QAP's 0.950). Scenes with the object near the edge of reach would be a harder and fairer test. They are only
worth recording if the frozen model sees where reach ends.

```bash
sbatch -J pilot_reach --export=ALL,STAGE=reach qap/scripts/pilot.sbatch
```

About 10 minutes, no simulator, calibration tasks only. It moves the object that must be grasped, in the model's input,
and prices the step the way G4 is priced. Moves of the same length are compared, one ending inside reach (at most 0.70 m
from a base) and one outside (at least 0.90 m), so a price that only follows the movement scores 0.5.

Limits fixed before the first run: matched AUC of the graph price at least 0.80, lower end of its interval above 0.65,
at least two tasks compared. All pass: record edge-of-reach scenes. Otherwise: do not.

It edits the input, so it tests the distance model only. In real scenes the recorded play would differ as well.
Results: the log and `qap_runs/pilot/REACH.md`.

## Limits

- One task and two boxes: a go / no-go test, not a result for the paper.
- The goal states come from the planner (oracle intent), as in the main QAP row. The human clip is not used.
- A rule that is told what a shut lid means solves these scenes; it is listed as a reference. The claim is that QAP
  needs no such hand-written rule.
- The right arm is turned aside so that two boxes fit.
