# Week 5 run guide: ablations and analyses

Week 5 fills the ablation table of the paper (Table 2 in the current PDF; your plan calls it Table 3) and the analyses. Most rows only relabel the
multi-step instances under a changed setting and look up rollouts that already exist, so they take
minutes. The rows that change the distance model need a new training of about a day each.

Everything runs through `qap/scripts/week5.sbatch`, one stage per job, submitted from the repository
root. Logs go to `<job-name>_<jobid>.out`.

**Status: the code has passed static checks only. Nothing has been run yet.** Read the log of the first
`quick` job before queueing more.

---

## 1. Order

| # | job | GPU | time | gives |
|---|---|---|---|---|
| 1 | `status` | no | 1 min | what is trained, priced and missing |
| 2 | `quick` | 1 | ~2 h (estimate) | all rows without retraining, all analyses, tables, figures |
| 3 | `train`, first pair | 2 | ~25 h | symmetric model (HILP) + second seed of the main model |
| 4 | `train`, second pair | 2 | ~25 h | third seed + MRN |
| 5 | `update` | 1 | ~30 min (estimate) | prices the new models and rebuilds every table |

Week 5 needs only the finished Week 2–4 outputs. ZILOT and RHyME do not block it: their curves join the
degradation figure when their results exist and `tables` is run again.

### 1. Status

```bash
sbatch -J w5_status --gres=none --export=ALL,STAGE=status qap/scripts/week5.sbatch
```

Every line under "inputs from earlier weeks" should say `ok`, except RHyME and ZILOT while they are running.

### 2. All ablations without retraining

```bash
sbatch -J w5_quick --export=ALL,STAGE=quick qap/scripts/week5.sbatch
```

It prices the trained models (`tmd_iqe`, `qrl_iqe`) in 20 small runs, scores their ranking, writes a first
table, trains the goal heads for 1, 2 and 3 contexts with 3 seeds, and writes the tables again. If it stops,
submit it again: finished cost runs and goal heads are skipped.

Check the log:

```bash
grep -E "^===|self-check|week4/labels|FAILED|WARNING|FIGURES|finished" w5_quick_*.out
```

- Two kinds of `self-check` line must appear: the fast label rule gives the same labels as the SAP solver, and
  the new scores equal the Week 3 / Week 4 code. The job stops if either is wrong.
- `1.0000 of the main labels equal week4/labels_test.json`: the main row is the QAP row of your Week 4 table.
  Its test macro-F1 should be 0.950 again.

### 3–4. Retraining

Two models side by side in one job with 2 GPUs:

```bash
sbatch -J w5_train1 --gres=gpu:2 --mem=192G --export=ALL,STAGE=train,RUNS="hilp_l2 tmd_iqe_s1" qap/scripts/week5.sbatch
```

```bash
sbatch -J w5_train2 --gres=gpu:2 --mem=192G --dependency=afterok:<w5_train1 jobid> --export=ALL,STAGE=train,RUNS="tmd_iqe_s2 tmd_mrn" qap/scripts/week5.sbatch
```

With one GPU, drop `--gres` and `--mem`; the models in `RUNS` then train one after another.

| model | row | priority |
|---|---|---|
| `hilp_l2` | asymmetry: the symmetric model named in the frozen predictions | must |
| `tmd_iqe_s1`, `tmd_iqe_s2` | training seeds 2 and 3 of the main method | must for "three seeds everywhere" |
| `tmd_mrn` | IQE vs. MRN, only the head changes | should |
| `tmd_iqe_p00`, `tmd_iqe_p25` | less play in training | not in the proposal: its play budget is the test-time play of Sec. 4.3, which `quick` covers |
| `tmd_l2` | asymmetry with only the head changed | could |
| `qrl_mrn` | MRN under the QRL objective, 200k steps | skip unless asked for |

- **Time.** 25 h is measured for the main model only (0.64 s/step, 140k steps). The l2 and MRN heads are
  simpler and may be faster. Read the real speed after a few minutes:

  ```bash
  for r in hilp_l2 tmd_iqe_s1; do tail -1 qap_runs/runs/${r}_k5/log.jsonl | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); s=r['sec']/r['step']; print('$r', r['step'], f'{s:.2f} s/step, {(140000-r[\"step\"])*s/3600:.1f} h left')"; done
  ```

- **Resume.** Training now continues where it stopped: submit the same line again. It saves every 10k steps,
  so a stop costs at most ~1.8 h. `state.pt` in the run folder means "not finished"; it is deleted at the end,
  and models that still have one are never used in a table.
- **Old checkpoints are safe.** Training refuses to overwrite a `ckpt.pt` that has no `state.pt`.
- **Memory.** 192G is twice what one Week 2 training was given. The limit is 256G per user.

### 5. After every training

```bash
sbatch -J w5_update --export=ALL,STAGE=update qap/scripts/week5.sbatch
```

Tables only (CPU, for example after new ZILOT or RHyME results):

```bash
sbatch -J w5_tables --gres=none --export=ALL,STAGE=tables qap/scripts/week5.sbatch
```

---

## 2. What to read

All in `$QAP_DATA_ROOT/week5/`:

| file | contents |
|---|---|
| `ABLATIONS.md` | frozen predictions with verdicts, all rows on test and val, accuracy by step group, executors, ranking |
| `ablation_table_test.tex` | the paper's table |
| `figures/*.png, *.pdf` | one per analysis |
| `ablations.json`, `analyses.json`, `ranking.json` | every number, with intervals and seeds |

```bash
less qap_runs/week5/ABLATIONS.md
```

**Metrics.** *Macro-F1* scores the C / S / A labels. *Handled* is the share of steps that were done
successfully, or dropped when no feasible object existed. It is the outcome in which dropping can help, since
dropping can never raise "achieved". *Goal
fraction* is the longest in-order run of achieved intents over the number of feasible steps (proposal, Sec. 6.4;
infeasible steps are skipped, so that perfect behaviour scores 1). *False abstention* is the share of feasible steps dropped. *False
substitution* is the share of infeasible steps labelled S.

### The table, row by row

| plan item | rows | how |
|---|---|---|
| asymmetry | `sym_avg`, `sym_min`, `hilp_l2`, `tmd_l2` | the main model made symmetric at test time (no training), and trained symmetric models |
| functional vs. visual cost | `visual_human`, `visual_robot` | SAP unchanged, price = DINOv2 cosine to the human clip, or to robot scenes with the demonstrated object |
| drops on/off | `drops_off`, `drops_forced` | realise every step; or drop only the impossible |
| calibrated vs. percentile | `tau_pct`, `tau_pct_inst` | percentile tuned on calibration instances |
| ordered vs. unordered | `unordered`, `dropdtw` | partial OT; Drop-DTW on the same costs |
| λ ∈ {0, λ̂, ∞} | `main` (0), `lam_hat`, `lam_inf` | λ̂ as defined below |
| capacities | `no_capacity` | |
| QRL/TMD, IQE/MRN | `qrl_iqe`, `tmd_mrn`, `qrl_mrn` + ranking table | |
| contexts per task | `ctx1`, `ctx2`, `ctx3` | perceived intent, compared with 3 contexts |
| ensemble size | `k1`, `k3` | members of the trained models |
| play budget | `graph_play00/25/50` | test-time play (proposal, Sec. 4.3); `tmd_iqe_p00/p25` (training play) only if you train them |
| executor | "Executor" table | main labels under planner, state ACT, state DP, gcact, AWR |

### The analyses

| plan item | figure |
|---|---|
| risk–coverage | `risk_coverage` |
| false abstention at α | `false_abstention` (α from 0.02 to 0.5, against the line rate = α) |
| label errors by margin (Theorem 4) | `margin_errors` |
| degradation over grades | `degradation` (labelling methods; end-to-end baselines) |
| timing × grade | `timing_grade` |
| faithfulness–success over λ | `lambda_frontier` |
| embedding error vs. success | `distance_error`, `intent_error` |

Also drawn: `ablations` (all rows with intervals), `drops_crossover`, `asymmetry`, `budgets`, `ranking`.

---

## 3. Seeds and intervals

- **Intervals.** 95% bootstrap over instances, 1000 resamples, the same resamples for every row, so
  differences are paired. They do not cover the spread over seeds; that is printed separately as ±.
- **Rows on the main model** use its training seeds: one now, three after `tmd_iqe_s1` and `tmd_iqe_s2`.
- **Retrained variants** have one training seed as a 5-member ensemble. To get several seeds without five more
  days per variant, each is also scored through its single members (`<model>_k1`: 5 initialisations, compared
  with `k1`, the single members of the main model). The members of one ensemble see the same batches, so this
  understates the spread between full trainings. Say so if you report it.
- **Contexts** use 3 goal-head seeds.
- **Tuning.** Percentiles, OT mass and τ use the calibration instances, λ̂ the validation scenes (so the val row of
  `lam_hat` is in-sample). Both come from the calibration tasks; the test tasks are never used.

---

## 4. Definitions, and limits to state in the paper

Checked against the proposal (`main_proposal`):

- **λ̂.** The proposal chooses λ "on validation to trade success against faithfulness" (Sec. 4.3) and gives no formula.
  Here λ̂ is the λ with the best harmonic mean of the two on the validation *choice pairs* (below). The harmonic
  mean is my choice; state it, or change it in `Priced.lam_hat` (`qap/week5/core.py`).
- **The main method uses λ = 0.** The proposal wants the validation choice. On the multi-step instances λ can only
  drop a substitution, or give a shared consumable to the copy step, so I expect validation to pick 0 there. Check it
  in the log: the `== val ==` part prints `multi-step lambda with the best faithfulness-success balance`. If it is not 0,
  the main row and the Week 4 QAP labels should be redone with that λ.
- **Embedding error** is the error of d_θ against the planner's path length, next to success (Appendix E). Here it is
  |log(d_θ / path length)| after removing one scale factor fitted on the calibration scenes. The planner's
  path is not the shortest one, so d* is only approximated. `intent_error` is an addition for the perceived tier: the
  share of wrong states in the goal set read from the clip.
- **Posterior temperature.** Risk–coverage uses ε = 1 in the units of d_θ (Sec. 4.3; about 50 transitions for TMD).
  Week 3 used 2 transitions, so its risk–coverage numbers differ.
- **Not covered here:** framewise IoU of the predicted segments (Sec. 6.4).

**Limits of the benchmark that affect these rows:**

- **λ.** Every multi-step scene offers one object, so λ can turn a step from S into A, never into C. The real
  trade-off is therefore measured on *choice pairs*: a scene with the demonstrated object and the G3 scene of
  the same task and seed, offered together as two options. No such joint scene is simulated; outcomes come
  from the two separate scenes.
- **Order.** Every step starts in its own scene, so steps are coupled only through a shared consumable. The
  ordered-vs-unordered row tests that coupling and nothing more.
- **Asymmetry.** The irreversible test tasks are also the consumable ones. The reversibility groups leave out the
  shared-consumable steps so that the two effects do not mix. The cleanest test is `undo` in the ranking table:
  successful irreversible runs against the same runs reversed, where a symmetric distance is at chance by
  construction.
- **HILP** changes the objective and the head together. `sym_avg` and `tmd_l2` change only the symmetry.
- **Executors are looked up**, not rerun. State ACT does not use the distance, so its outcomes hold for every row.
  gcact and AWR followed the main model's subgoals; for other distances they are approximate.
- **False abstention ≤ α** is only guaranteed when test and calibration steps are exchangeable. Val (same tasks,
  new scenes) is close to that; test has new tasks.
- **Many rows are compared at once.** Read a single interval that barely excludes 0 with care.

---

## 5. If something fails

| message | what to do |
|---|---|
| `closed form differs from the solver` or `self-check failed` | stop and send me the line; the tables cannot be trusted |
| `... is at step N but has no state.pt` | an old or hand-stopped model has that name; nothing was overwritten |
| `was written with other settings` | the run was started with other flags; use the original ones |
| `FAILED; last lines of ...` | the full log is the file it names in `week5/logs/`; submitting again redoes only the missing parts |
| a cost file cannot be read (`BadZipFile`) | the job was killed while writing it: delete that one `.npz` in `week3/costs_w5_<tag>/` and submit again |
| `tau = inf` for a row | over 10% of its feasible calibration scenes have no path in the graph; report it, do not tune it on test |
| `FIGURES THAT FAILED` | the tables are already written; send me the lines |

## Output layout

```
week3/costs_w5_<tag>/                       step costs, one folder per priced model (~20 MB; ~100 MB for main seeds)
week4/costs_perceived_bank_c<n>_s<s>/       perceived costs per number of contexts and seed
runs/<model>_k5/                            new distance models (state.pt only while training)
runs/goal_head_c<n>[_s<s>]/                 goal heads
week5/{ABLATIONS.md,ablation_table_test.tex,*.json,figures/,logs/}
```

The `costs_w5_*` folders can be deleted at any time; `STAGE=costs` rebuilds them.
