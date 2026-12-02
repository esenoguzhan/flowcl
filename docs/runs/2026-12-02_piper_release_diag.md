# Piper release diagnosis (Wed 2 Dec, offline): GPM's waits at the plate were a deferred release, but carrot did not make GPM hesitant. On the same observations GPM plans its release earlier than shift8 does; both models hold on the 2 Dec observations. The memory left release inputs no less protected than the rest.

**Status: exploratory, offline, no arm and no training.** This follows `runs/2026-12-02_piper_grape_retention.md`:
after carrot, the GPM checkpoint waited 10–38 s at the plate on three grape placements and held to the limit on two.
The plan was approved after two GPT reviews, whose points were checked against the logs and adopted (§6). The readings
were fixed before running.
- **Code:** `scripts/hw/piper_release_check.py` (`calibrate`, `replay`, `demos`, `memory`), `piper-table2` at
  `a4e39b5`, `8143e3d` and `145ba9f`. Tests: `tests/test_piper_release_check.py` (10).
- **Models:** shift8 `results/piper_weekend/plus45_shift8/.../final.pt`; GPM
  `results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0/checkpoints/stage1.pt`, serving grape by its
  task override.
- **Runs:** GPM's 10 grape runs of 2 Dec (174154–175357), and shift8's first run on each of the same held-out scenes
  on 30 Nov (153550 … 170042).

## 1. The measure: an opening planned within the executed ticks

- **How a chunk is played:** from p ≈ 1 to ≈ 9 (95 % of chunks, both days; the next request goes out at p ≥ 8).
- **When the fingers move:** only once the command passes the held width (about 49 mm for a grape).
- **The measure, "plans an executed opening":** the chunk's gripper target, interpolated over its executed interval,
  passes held + 10 mm.
- **Onset tick:** the first of the chunk's 16 ticks past held + 10 mm.

**Milestone 1 (`calibrate`) passed on all 20 runs:**
- every logged chunk reproduced from its logged seed (max error 5e-7, the logs' rounding);
- the executor's `raw_target` re-interpolated from the chunks and `sent_target` re-derived through the 0.25 m/s
  gripper limit, both exactly;
- every finger opening credited to the request that planned it. The fingers cross 0.05–0.8 s after the target, and
  on scene 7 the crossing falls in the next request;
- no holding request planned an executed opening that the fingers never made.

**14 of the 17 logged releases came from a chunk whose onset was tick 8 or 9**, the last executed ticks. The three
others: shift8's 23 (tick 7) and 73 (tick 4), and GPM's 69 (tick 1, grasped sideways).

## 2. The same observations, both models (`replay`, 16 shared seeds)

- **Primary, fixed before running: the first holding request inside the scene's plate region** (the demo's x-y at its
  post-grasp 30 mm command crossing, ± 40 mm).
  - Neither model plans an executed opening there on either day, for any seed: 0.00 on all 20 runs. The paired
    differences are 0 [0, 0].
  - **By the fixed rules the reading is "inconclusive".** The entry was a poor choice: x-y alone admits the arm while
    it is still 160–270 mm up, where holding is right for both models.
- **The requests after entry are informative (descriptive):**

  | Observations | shift8 opens, by request after entry 0 / 1 / 2 / 3 / 4 | GPM opens, same requests |
  |---|---|---|
  | shift8's, 30 Nov | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.02 / 0.13 / **0.50** |
  | GPM's, 2 Dec | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.03 / 0.00 / 0.00 / 0.00 |

  - **On shift8's own 30 Nov observations, GPM would open first on every scene.** It would have released on 23 and 69,
    where shift8 itself waited 18 s and held to the limit.
  - **On GPM's 2 Dec observations both models hold for long stretches** (7, 23, 34, 70). shift8 does not open on most
    of them at all.
  - **The logged 2 Dec releases were rare draws.** On the request that actually opened, GPM's share of seeds is
    0.06–0.25 on 3, 7, 16 and 64; shift8's is 0 on every 2 Dec releasing request.
- **Not height, not position over the plate.** Below 150 mm:

  | Observations | n | opens, shift8 | opens, GPM | 20–30 mm from the release point: shift8 / GPM |
  |---|---|---|---|---|
  | 30 Nov | 184 | rises below ~145 mm (100–110 mm: 0.21) | higher at every height (100–110 mm: 0.82; 110–120: 0.36) | 0.08 / 0.45 |
  | 2 Dec | 335 | ≤ 0.03 in every bin | ≤ 0.10 in every bin | 0.00 / 0.01 |

  The 110–140 mm bins are well covered on both days (2 Dec: 67, 59, 155 requests). Figure:
  `diag/gpm_grape/release_vs_height.png`.
- **On the 2 Dec observations GPM still plans to open, just too late:** 69 % of its request-seeds below 150 mm plan an
  opening somewhere in the chunk, but 2 % at tick ≤ 8. shift8 plans one in 10 %.
  - On 30 Nov observations, GPM: 86 % plan one, 29 % at tick ≤ 8.
  - So the deferral is GPM's onset sitting at ticks 9–15 on the 2 Dec observations.

## 3. Recorded demo frames (`demos`, open loop, 16 seeds)

Grape's 10 held-out demos, observations from 15 ticks before the recorded 30 mm command crossing up to it.

| | shift8 | GPM |
|---|---|---|
| **Initiation error** (predicted − recorded 30 mm crossing, ticks; later = positive) | | GPM − shift8 = **−2.6 [−3.6, −1.6]** |
| Agreement at held + 10 mm: both open / both hold / model early / model late | 165 / 1169 / 879 / 187 | 234 / 564 / **1484** / 118 |
| Premature openings in the carry (share of chunks) | 0.2 % | 1.5 % |

**On frames where the day cannot matter, GPM opens earlier than shift8 and earlier than the demonstrator.** This fits
the replay on 30 Nov observations, and the arm: GPM released 11–21 mm higher than shift8 on every scene both
released.

## 4. The memory (`memory`)

**The stage-0 capture was rebuilt exactly:**
- the 114 training demos, 28,710 windows, seed namespace `piper_grape_carrot__seq_ft__seed0`;
- all 91 layers match the stored basis (rank and projector) and their logged coverage.

Phases partition the windows: approach 2,622, grasp 1,710, carry 7,205, release 1,695, other 15,478.

| Phase | captured at 0.95 (median over layers) | at 0.99 | carrot's output change per unit input energy, ÷ carry's (median) |
|---|---|---|---|
| approach | 0.948 | 0.990 | 1.01 |
| grasp | 0.946 | 0.989 | 1.06 |
| carry | 0.949 | 0.990 | 1.00 |
| release | 0.947 | 0.989 | 1.03 |
| other | 0.952 | 0.990 | 0.94 |

**The release inputs were no less protected than the rest.** On no layer is the release 5 points below carry and
approach. Carrot's change is highest on release inputs on only 16 of 91 layers. Mechanism: **not supported**.

## 5. Readings (fixed before running)

- **Model effect (GPM opens less on the same observations): no.** The difference runs the other way: A's interval
  excludes 0 with GPM earlier, and after entry GPM opens more on 30 Nov observations.
- **States: not met formally** (floor at the entry request), so the fixed reading is **inconclusive**. Descriptively,
  the 2 Dec observations suppress executed openings in both models, at heights and positions where the 30 Nov
  observations do not.
- **Shared deferral: yes.** shift8 holds on its own 23 and 69 observations, where GPM would open. Both hold on the
  2 Dec ones.
- **Mechanism (C): not supported.**

**What this changes:**
- **Carrot did not make grape's release hesitant.** Within this checkpoint it made it more eager and higher. The long
  waits of 2 Dec came from something in those observations that pushes the planned opening past the executed ticks,
  for both models.
- **What that something is remains open.** It is not the height and not the x-y offset over the plate. The images
  (scene, light, how grape and plate appear in the wrist camera) or the other state dimensions remain. Light
  measured within the demos' range on both days.
- Not shown: anything about seq_ft, or a second seed.

## 6. The reviews, as adopted

The opening is counted only over the executed ticks (scene 69's tick-0 artefacts and scene 7's boundary-crossing
opening checked against the logs). Other points adopted:
- the plate point is taken from the demo's command crossing (demo 7 released with 4 mm of finger movement);
- demo windows are scored against the demonstrator's own commands, which pass the threshold within the executed ticks
  in only 22 of 150 windows;
- "states" and "inconclusive" have distinct rules;
- the 0.99 comparison uses a rebuilt, validated capture;
- the change per unit energy is `output_change(...)["energy"] / trace(K)`.

Not foreseen by either: the entry request's floor (§2).

## 7. The fixes, revisited

- **ε 0.99, release-balanced memory: dropped.** The release inputs were protected as well as everything else, and GPM
  is not the hesitant model.
- **Recipe, the executed-prefix and gripper-event weighting: supported by the shared deferral, not tested.** The
  waits come from onsets just past tick 8 in both models.
- **Data: possibly,** once the 2 Dec factor is known.
- **Deployment, not zero-shot (reported separately only):** replan 12 plays a chunk to about tick 13. On the 2 Dec
  observations below 150 mm, 27 % of GPM's request-seeds plan an onset at tick ≤ 12, against 2 % at ≤ 8 (shift8: 2 %
  against 1 %). An open-loop count only.
- **Next, offline and cheap: find the 2 Dec factor.**
  - For 2 Dec holding requests below 150 mm, swap in the images or the state of the nearest 30 Nov request of the
    same scene, and replay both models.
  - Whichever swap restores the openings is the factor.
  - Then choose between data, recipe, or a same-day alternated arm session.

## 8. Files

```
results/piper_rollouts/2026-12-02/diag/gpm_grape/
  release_calibrate.json                # Milestone 1, per run and holding request
  release_replay.json, release_vs_height.png   # B: both models, both days, 16 seeds
results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0/release_check/
  demos.json                            # A (also beside shift8's checkpoint)
  memory.json                           # C: per layer and phase, validation included
```
