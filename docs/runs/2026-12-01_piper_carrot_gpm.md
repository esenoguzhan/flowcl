# Piper grape → carrot under GPM (Mon 30 Nov – Tue 1 Dec): offline, the F1 grape model kept its held-out behaviour almost unchanged after 36,200 carrot steps, and learned carrot as well as a carrot-only policy did; the grape probe's 7.4× rise is mostly lost fit to the training demos. No arm run yet

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). This is the first continual run on the arm's
own data. Only offline checks so far; there is no pass rule, and the arm decides. One seed and one method (GPM e99).
There is no seq_ft contrast (the user's choice), so **this run cannot say how much of grape's retention is due to GPM**.
- **Code:** `9a2e6bb` on `piper-table2` (registry, `--init-stage0-checkpoint`, the server's `--task`, the queue and the
  summary script). The flow-loss check of §5 is `scripts/hw/piper_flow_loss_diag.py`, run after the queue.
- **Queue:** `scripts/queue_piper_carrot.sh`, tmux `piper_carrot`, Mon 30 Nov 22:48 – Tue 1 Dec 10:19,
  **"QUEUE DONE ok"**. Every step rc 0, no retries. Logs are in `results/piper_queue/carrot/`. No reboot, no Xid in the
  kernel log, GPU max 84 °C.
- **Plan:** `~/.claude/plans/i-have-recorded-new-tingly-dewdrop-of-95ffe3fc-efcc-45eb-90e3-51190356864d.md` (approved
  30 Nov, after two GPT reviews).

## 1. The carrot data

`~/piper_datasets/carrot_pot` was recorded Mon 30 Nov, 18:04–19:29, under lamps: 114 demos labelled "pick up the carrot
and put it in the pot". The table and front-camera pose are the same as `new_grape`'s, so the embodiment
`agilex_piper_table2_336` and its mask carry over (checked on the review sheets).

- **Episode 83 is broken in the recording, and is left out.**
  - It has 229 uniform data rows, but both videos give its span 257 frames. The 28 extra frames have no known position.
  - `prepare_piper.py --review` refused it: "video span … does not hold its 229 rows".
  - `video_spans(..., skip=)` now lets an excluded episode keep its own frame count, so the later episodes still line up.
- **Registry task `carrot_pot_trim2_ho10_336`:**
  - 113 episodes kept: 103 train, and 10 are held out (raw 5, 16, …, 104, every 11th from 5, fixed before training).
  - Both of B's trims apply.
  - The cache holds 23,111 training windows (18.3 GB).
- **Grape's frozen normalisation fits carrot.** The stop rules were fixed before the check: no NaN, the gripper in metres,
  and every joint's 1st/99th percentile within ±10. None fired. In grape's normalised units, carrot's actions stay
  within grape's own range: the highest is j6 p99, 3.6 for carrot against 2.7 for grape. The gripper targets are
  identical (0 and 0.0997 m).

## 2. The two runs

Both use the shift8 recipe (daylight 0.3, shadows 0.5 with the table2 maps at share 0.5, an 8 px shift, AMP). Both run
36,200 steps = round(45,000 × 23,111 / 28,710, −2), the same ~100 passes over the data as shift8.

| | **GPM (e99)** | **Carrot alone** |
|---|---|---|
| Run | `results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0` | `results/piper_carrot/shift8/single__piper__carrot_pot_trim2_ho10_336__seed0` |
| Start | the F1 grape model, plus45_shift8 held-out `final.pt` (`8d57cfa56a38ae46…`), adopted as stage 0 untrained | where shift8 started: pretrained encoders, the rest new (gate0) |
| Stats | grape's, frozen (§3.3) | carrot's own |
| Training | stage 0: 8.6 min memory capture; stage 1: carrot, 5 h 38 min (0.56 s/step) | 5 h 31 min |

**Why e99 stands for plain and adaptive here.** With two tasks, plain `gpm`, `gpm_e99` and adaptive `gpm_ne90` train
identically:
- all three build grape's memory at ε 0.95;
- carrot is projected against that memory in every variant.

They differ only in the memory extended after carrot, which matters for a third task. That memory can be rebuilt from
`stage1.pt` with one carrot capture.

**The grape model is the held-out one.**
- It was trained on 114 grape demos; `new_grape`'s scenes 3, 7, 16, 23, 28, 34, 64, 69, 70 and 73 were never trained on.
- The GPM memory, the stats and the probe batch all come from those 114 training demos.
- No grape example enters carrot's optimiser updates.
- These ten scenes already chose shift8 (the weekend rule) and ran in two arm sessions, so **grape's success on them is
  potentially optimistic**. A before/after comparison on them is still paired and fair.

## 3. The mechanics, checked

| Check | Result |
|---|---|
| Stage 0 = the grape checkpoint | bitwise, 0 of 656 tensors differ (`identity_stage0.json`) |
| Memory capture covers grape's training data | 28,710 windows visited = the training dataset's size; 513 s |
| Grape memory (ε 0.95) | 91 layers; median rank 29 % of the input dimension; 1 layer exhausted |
| Probe baseline reproduces | 0.027592 on both evaluations of the unchanged weights |
| Carrot trained under the projection | max residual 0.069 of the bound over 91 layers |
| Overlap of carrot's inputs with grape's memory | median 94 % of carrot's input energy (min 90.5 %) already lies inside grape's memory |

The overlap is large: same table, same arm, same cameras. Most of carrot's gradient therefore points into protected
directions, and carrot is learned in the remaining few percent.

## 4. Offline results (`summary.md` in the GPM run)

### Grape on its 10 held-out scenes: shift8 (before carrot) against GPM (after carrot)

| | shift8 | GPM | Holding the last command |
|---|---:|---:|---:|
| Joint MAE, executed ticks (rad) | 0.0278 | 0.0296 (+6 %) | 0.0417 |
| Gripper MAE (mm) | 5.3 | 7.1 | |
| Relit approach MAE (rad, `front_maps_wrist`) | 0.0201 | 0.0199 | |
| Relit release recall | 0.97 | 1.00 | |
| Relit plausible reach | 0.76 | **0.51** | |
| Clean plausible reach | 0.70 | 0.80 | |
| Leaves home within 2 s: sun / transition / demo light | 0.97 / 0.98 / 1.00 | 1.00 / 1.00 / 1.00 | |

- **Per scene, the joint error rises on 8 of 10, by at most 0.010 rad** (scene 3: 0.025 → 0.035). Approach error
  falls on 7 of 10.
- **Plausible reach is the one measure that moved.** It asks whether the first moving chunk points the way the recording
  moves (cosine ≥ 0.5).
  - Under relit light it falls on 7, 16, 23 and 28 (28: 1.00 → 0.06) and rises on 3.
  - In clean light it rises.

  A first chunk that points elsewhere does not by itself mean a miss: shift8 placed 70 on the arm with plausible reach
  0.00 there. It is the first thing to watch on the arm.
- **On grape's training episodes the drop is larger:** joint 0.0075 → 0.0169 rad, gripper 1.2 → 3.6 mm. See §5.
- **The start check served grape through the override:**
  - the instruction was "pick up the purple grape and put it on the blue plate";
  - the start pose was grape's;
  - it recorded `task_override` {checkpoint `carrot_pot_trim2_ho10_336`, served `new_grape_plus_trim2_ho10_336`}.

### Carrot on its 10 held-out demos: carrot alone against GPM

| | Alone | GPM | Holding the last command |
|---|---:|---:|---:|
| Joint MAE, executed ticks (rad) | 0.0293 | 0.0271 | 0.0468 |
| Gripper MAE (mm) | 6.0 | 6.0 | |
| Relit approach MAE (rad) | 0.0236 | 0.0192 | |
| Relit release recall | 0.90 | 0.95 | |
| Relit plausible reach | 0.77 | 0.71 | |
| Training episodes, joint MAE | 0.0087 | 0.0063 | |

- **GPM learned carrot at least as well as the carrot-only policy.** Its joint error is lower on 8 of the 10 demos.
- **The relit release miss is one demo, 82** (alone 0.00, GPM 0.50); every other demo is 1.00 for both.
- **A likely reason:** GPM started from a policy already fitted to this table, arm and cameras, while carrot alone
  started where shift8 did. This is untested.

### The grape probe (a fixed batch of 64 grape training windows, every 1,000 carrot steps)

| Carrot step | 0 | 1,000 | 2,000 | 5,000 | 10,000 | 20,000 | 30,000 | 36,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Loss | 0.0276 | 0.0468 | 0.0527 | 0.0690 | 0.1036 | 0.1595 | 0.1997 | 0.2036 |
| / step 0 | 1.00 | 1.69 | 1.91 | 2.50 | 3.76 | 5.78 | 7.24 | 7.38 |

The rise is fast in the first 1,000 steps and keeps going. It flattens only as the learning rate decays to zero.

## 5. Why the probe and the held-out check disagree

The probe rose 7.4×, while grape's held-out open-loop error rose 6 %. `scripts/hw/piper_flow_loss_diag.py` asks why
(`flow_loss_diag.json`). It computes the flow loss on every 2nd window of clean frames, with a fixed s and noise per
window, the same for every checkpoint.

| Grape windows | shift8 | GPM | Ratio |
|---|---:|---:|---:|
| Training episodes, first 10 | 0.021 | 0.128 | 6.2× |
| Training episodes, last 10 | 0.022 | 0.170 | 7.9× |
| **Held out** | **0.432** | **0.550** | **1.27×** |
| (shift8 on carrot's held-out demos, a task it never saw) | 0.884 | | |

- **shift8 had memorised its training demos:** its flow loss is 20× lower on them than on held-out scenes.
- **Carrot training removed most of that in-sample fit** (6–8×, the probe's rise). On the held-out scenes the loss rose
  27 %. Roughly, of the gap between grape before carrot (0.43) and a task never trained (shift8 on carrot, 0.88), a quarter
  was given up; the two tasks differ, so this is only a scale.
- **The held-out rise is spread over flow time,** in every s bin from 0.106 → 0.142 to 1.081 → 1.345. It is not
  confined to one end.
- **The probe is in-sample by design** (`probe_loss.py` draws from the training dataset). Here it measures the training
  demos' fit, which the held-out scenes never had. The LIBERO precedent agrees: in the GPM pilot, Spatial's probe rose
  4.5× while its success went from 90 % to 80 % (`runs/2026-09-23_gpm_pilot.md`). At a similar probe loss, tasks kept
  between 2 % and 90 % (`runs/2026-09-24_gpm_forgetting_diagnostics.md`).

## 6. What this shows, and what not

- **Shown, offline:** after 36,200 carrot steps under GPM, grape's held-out open-loop behaviour is close to the F1 model's.
  - Joint error rose 6 % and is still well below holding the last command.
  - Approach error, release recall and departure from home are unchanged.
  - The one exception is the first-reach direction under relit light.
- **Shown, offline:** the same checkpoint does carrot at least as well as a carrot-only policy.
- **Not shown:** closed-loop success on either task. Offline error is not success; the arm decides.
- **Not shown:** that GPM caused the retention. Without seq_ft on the same data, grape's retention cannot be attributed.
  Carrot may simply interfere little with grape (different object and goal, but the same table).
- **Not shown:** that the policy reads the instruction. In separate scenes the objects differ, so the image alone can
  pick the task. The single-task stages give it no reason to read the words (`status.md` §2, the F2 lesson).
- One seed; held-out grape scenes potentially optimistic (§2).

## 7. Next: the arm session (not run)

1. **Grape retention, same day:** shift8 `final.pt` and GPM `stage1.pt` on grape's 10 held-out layouts. One run each per
   scene, the order alternated per scene.
   - Serve grape from the GPM checkpoint with `serve_piper.py --task new_grape_plus_trim2_ho10_336`.
   - Watch the first reach on 7, 16, 23 and 28.
2. **Carrot:** GPM `stage1.pt` and carrot alone on carrot's 10 held-out layouts (raw 5, 16, …, 104), the order alternated.
3. **Same-scene instruction test:** both objects and both destinations in view, one layout and one start pose, each
   instruction given to the same `stage1.pt`.
   - Alternate the order, and swap the object positions across layouts.
   - Record the first object grasped and whether it was placed.
   - **Prediction, written first:** a single-task-trained base often ignores the instruction (LIBERO `language_cl`), so
     with both objects in view it may follow the scene, not the words.

## 8. Files

```
results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0/
  checkpoints/stage0.pt, stage1.pt     # stage 0 = shift8 final.pt bitwise; stage 1 = after carrot
  identity_stage0.json                 # 0 / 656 tensors differ
  train/stage0_record.json             # adoption: capture windows, 513 s, probe repeat; init checkpoint sha
  train/stage1_record.json, stage1_losses.json, stage1_probes.json
  method/memory_task{0,1}.pt, gpm_logs_task{0,1}.json
  offline_check_{grape,carrot}.json, relight_check_{grape,carrot}.json, start_check_grape.json
  summary.md                           # the tables of §4 (scripts/hw/piper_cl_summary.py)
  flow_loss_diag.json                  # §5 (scripts/hw/piper_flow_loss_diag.py)
results/piper_carrot/shift8/single__piper__carrot_pot_trim2_ho10_336__seed0/
  checkpoints/final.pt, step_015000.pt, step_030000.pt, offline_check.json, relight_check.json
results/piper_queue/carrot/            # queue.log, per-step logs, gpu.csv, stats_check.txt, cache_build.log
```
