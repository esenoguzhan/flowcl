# Piper baselines (Mon 14 – Wed 16 Dec): offline, after grape → carrot → sausage, 20 % replay stays level with GPM e999 on all three tasks (held-out 0.0286 / 0.0291 / 0.0237 rad against 0.0303 / 0.0275 / 0.0243); sequential LoRA forgets as much as seq_ft on grape (0.0388 against 0.0405) and more on carrot (0.0418 against 0.0360). No arm run yet

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). The last two baselines of the forward
three-task design: LoRA as one chain, and replay. Offline checks only; the arm session is Wed 16 Dec 13:00. One seed
per method. The comparison is with GPM e999 (25 of 30 on the arm, 7 Dec) and seq_ft (13 of 30, 14 Dec), not with the
reverse run.
- **Code:** `04f8629` on `piper-table2` (`266586c` the LoRA chain, `5a72d9c` replay and the output checks, `04f8629`
  replay's step estimate).
- **Window:** `gpu_window_1214_2306` (`queue_window.sh --deadline 2026-12-16T13:00:00+01:00 --no-e3 --piper-queue
  baselines`), Mon 14 Dec 23:06 – Wed 16 Dec 06:51, **"QUEUE DONE ok"**, `WINDOW DONE piper=0 e3=- gpu_idle=yes`. Every
  step exited 0 on its first try; there was no reboot and the GPU peaked at 85 °C. `piper_queue_outputs.py ready` passes for all 7 baseline
  runs: checkpoints, records, artifacts, parents, seed namespaces and reports. Logs:
  `results/piper_queue/baselines/queue_20261214_230651/`.

## 1. The two runs

Both follow e999's and seq_ft's path: grape is the F1 grape model (`8d57cfa5…`), adopted untrained, then carrot 36,200
steps, then sausage 72,400 by resume of stage 1. The shift8 recipe, batch 64 and the seed namespace
`piper_grape_carrot__seq_ft__seed0` are also the same.

| | **LoRA, three tasks** | **Replay, 20 % (`replay_p20`)** |
|---|---|---|
| Stage 1, carrot | `piper_grape_carrot__lora__seed0/…/stage1.pt` (`59804c105332d2f6…`), the weekend's | `piper_grape_carrot__replay_p20__seed0/…/stage1.pt` (`50ea310ba6c368b2…`) |
| Stage 2, sausage | `piper_grape_carrot_sausage__lora__seed0/…/stage2.pt` (`0c2b8eda8cf53e3b…`) | `piper_grape_carrot_sausage__replay_p20__seed0/…/stage2.pt` (`0f900d6f1d6ead3d…`) |
| Trains | rank-16 adapters, 2.06M parameters, merged after each task; lr 3e-5 (selected on LIBERO, not retuned) | all 53.95M parameters; lr 1e-4, as seq_ft |
| Training time | 13 h 37 min for sausage (0.677 s/step) | 5 h 37 min + 11 h 18 min (0.56 s/step) |
| Mean loss, last 50 steps of sausage | 0.075 | 0.018 |

**Replay here keeps LIBERO's share, not its count** (the user, 14 Dec: "20% of demos, as LIBERO's share"). LIBERO's
buffer is the first 10 of each finished task's 50 demos; here it is the first 20 %, rounded to nearest: grape 23 of 114,
carrot 21 of 103, sausage 22 of 109 (written, never read). Half of each batch comes from the buffer, split equally
over the finished tasks. The checkpoints confirm it: grape demos 0–22 and carrot demos 0–20 in `stage2.pt`. The
adoption check found 0 of 656 tensors different.

**It is called the replay reference, not the upper bound.** It stores old data, so it is not a candidate method.
LIBERO's upper bound is joint multitask training, which has not been run on Piper.

## 2. Held-out offline error

Joint MAE over the executed 8 ticks (rad) / gripper (mm), on each task's 10 held-out demos (`offline_check_<task>.json`).

| Task | Single-task model | e999 | seq_ft | **LoRA** | **replay_p20** |
|---|---|---|---|---|---|
| grape, after carrot | 0.0278 / 5.3 | 0.0296 / 7.1 | 0.0381 / 10.0 | 0.0341 / 8.8 | 0.0294 / 5.2 |
| carrot, after carrot | 0.0293 / 6.0 | 0.0271 / 6.0 | 0.0272 / 5.7 | 0.0288 / 6.2 | 0.0260 / 5.8 |
| **grape, after sausage** | 0.0278 / 5.3 | 0.0303 / 7.1 | 0.0405 / 12.3 | **0.0388 / 8.2** | **0.0286 / 5.3** |
| **carrot, after sausage** | 0.0293 / 6.0 | 0.0275 / 5.8 | 0.0360 / 6.6 | **0.0418 / 5.6** | **0.0291 / 5.3** |
| **sausage, after sausage** | 0.0254 / 4.9 | 0.0243 / 5.1 | 0.0244 / 4.7 | **0.0264 / 5.2** | **0.0237 / 5.2** |

"After carrot" for e999 is its stage 1, the e99 grape → carrot run.

Scene by scene after sausage (mean difference in rad, 95 % bootstrap interval over the 10 scenes, scenes with the
lower error):

| | grape | carrot | sausage |
|---|---|---|---|
| LoRA − e999 | +0.0085 [+0.0055, +0.0120], 0 of 10 | +0.0144 [+0.0118, +0.0172], 0 of 10 | +0.0021 [+0.0011, +0.0030], 1 of 10 |
| LoRA − seq_ft | −0.0019 [−0.0047, +0.0009], 7 of 10 | +0.0057 [+0.0032, +0.0082], 1 of 10 | +0.0020 [+0.0013, +0.0029], 0 of 10 |
| replay − e999 | −0.0017 [−0.0045, +0.0010], 5 of 10 | +0.0012 [−0.0019, +0.0054], 6 of 10 | −0.0007 [−0.0014, +0.0001], 7 of 10 |
| replay − seq_ft | −0.0121 [−0.0162, −0.0080], 10 of 10 | −0.0075 [−0.0109, −0.0042], 9 of 10 | −0.0007 [−0.0011, −0.0003], 8 of 10 |

- **LoRA does not protect the earlier tasks.** It learned carrot (0.0288 after carrot), then lost it during sausage
  (0.0418). On carrot it ends worse than seq_ft in 9 of 10 scenes.
- **LoRA also fits the last task least well**: 0.0206 rad on sausage's training demos, against 0.0040 for seq_ft and
  0.0095 for e999. The held-out gap is small (+0.002).
- **Replay and e999 cannot be told apart offline** on any task; every interval includes 0. Replay's worst scenes are
  carrot 82 (0.0475, against 0.0304) and grape 69, 73 and 70 (0.0405, 0.0404, 0.0355).

## 3. Relight, start and release checks, after sausage

| | e999 | seq_ft | LoRA | replay_p20 |
|---|---|---|---|---|
| Grape: openings on time / plausible reach | 0.4 / 0.6 | 0.1 / 0.3 | 0.3 / 0.4 | 0.5 / 0.7 |
| Grape: releases on time / early | 1.0 / 0.1 | 1.0 / 0.8 | 1.0 / 0.0 | 0.8 / 0.1 |
| Carrot: releases on time / plausible reach | 0.9 / 0.8 | 0.1 / 0.7 | 0.2 / 0.8 | 0.9 / 0.8 |
| Sausage: releases on time / plausible reach | 1.0 / 1.0 | 1.0 / 0.8 | 1.0 / 0.9 | 1.0 / 0.6 |
| Release pair, grape's demos: executed, after carrot → after sausage | 0.72 → 0.70 | 0.74 → 0.30 | 0.76 → 0.67 | 0.43 → 0.46 |
| Release pair, carrot's demos: the same | 0.48 → 0.33 | 0.48 → 0.00 | 0.46 → 0.00 | 0.48 → 0.20 |
| Grape start check, leaves home within 2 s: sun / transition / demo light | 1.00 / 0.94 / 1.00 | 0.92 / 0.98 / 1.00 | 1.00 / 1.00 / 0.99 | 0.97 / 0.75 / 1.00 |

The first four rows are the clean frames of `relight_check_<task>.json`; the release rows are
`release_check/pair.json`.
- **LoRA's carrot release is gone**, as seq_ft's was: never released in 0.96 of the draws.
- **Replay executes fewer grape releases than the others from carrot onwards** (0.43), and defers carrot's after
  sausage (0.20). It also stays home more often on the frames of 24 Nov's 15:00–15:39 light (0.75).

## 4. Predictions before the arm session

Written by Claude on Wed 16 Dec, before any run, from the checks above:
- **LoRA:** sausage level with seq_ft and e999 (about 8); carrot at most 5, failing at the release; grape at most 3.
- **Replay:** within 3 scenes of e999 in total (25); its weak point is slow or missing releases, on grape and carrot.

On 14 Dec the same checks ranked seq_ft's tasks correctly but named the wrong failing step (release; the arm failed at
the grasp). So the step named here is weak evidence.

## 5. What this shows, and what not

- **Shown, offline and on one seed:** sequential merged LoRA does not retain the earlier Piper tasks, and replay at
  20 % does, at e999's level.
- **Not shown:**
  - **Success on the arm.** Offline error has not located the failing step before.
  - **That replay retains all of grape's data.** Its 23 grape demos are the first 23 training demos, all from
    `new_grape` (raw 0–26 without the held-out 3, 7, 16, 23). None is from `new_grape_2`, which was recorded for the
    layouts of held-out 28, 69 and 70 (plate by the base, grape next to the plate).
  - **Replay's training error as a measure of retention.** The check reads training demos 0–9, which are in the buffer,
    so its low values (grape 0.0032, carrot 0.0037) only show that it fits the demos it replays.
  - **Equal exposure to the new task.** Half of replay's batch is old data, so it sees half the new-task samples of the
    other methods at the same number of steps.
  - **LoRA's best setting on Piper.** Rank and learning rate come from LIBERO.

## 6. Next

- **LoRA's arm session is done** (added Wed 16 Dec, afternoon): 15 of 30 in sun and 9 of 30
  repeated without it, `runs/2026-12-16_piper_lora_arm.md`. The
  predictions in §4 were wrong for it on sausage (5, not 8) and grape (6, not at most 3).
- **Replay's is done too:** 23 of 30 (21 by first runs), `runs/2026-12-16_piper_replay_arm.md`. Its prediction in §4
  held for the total as counted.
- **Arm, Wed 16 Dec 13:00:** each model's `stage2.pt` on the same 30 held-out scenes as e999 and seq_ft; then
  `stage1.pt` on grape and carrot, as for seq_ft. Same counting rule and robot settings as on 14 Dec (replan 8, blending
  off, 60 s).
