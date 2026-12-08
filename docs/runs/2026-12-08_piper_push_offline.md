# Piper push, the fourth task (Mon 7 – Tue 8 Dec): offline, GPM e999 learned push better than a push-only policy (held-out joint error 0.0374 against 0.0433 rad), but training on push moved all three earlier tasks: sausage most (0.0243 → 0.0323, worse on 10 of 10 scenes and now worse than sausage alone), carrot's release later. No arm run yet

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). The first training on the fourth Piper task
(`push_pot_trim2_ho10_336`, "push the pot to the pink plate"), and the first four-task continual model. Offline checks
only. No pass rule was fixed for this queue: the plan listed what the morning review reads, and left the choice to the
arm. One seed and one method (GPM e999). There is no seq_ft contrast, so this run cannot say how much of the earlier
tasks' retention is due to GPM.
- **Code:** `bc9751b` on `piper-table2` (registry, the curriculum `piper_grape_carrot_sausage_push`, the queue
  `scripts/queue_piper_push.sh`, tests).
- **Plan:** `~/.claude/plans/now-lets-start-todays-mutable-bubble-of-2fbf2e9d-ea46-45a8-a621-d00032dec4da.md`
  (7 Dec; a GPT review was accepted: read the JSONs in the morning, since "QUEUE DONE ok" only means the checks ran).
- **Window:** `gpu_window_1207_1731` (`queue_window.sh --deadline 2026-12-08T13:00:00+01:00 --no-e3 --piper-queue push`),
  Mon 7 Dec 17:31 – Tue 8 Dec 05:16, **"QUEUE DONE ok"**, `WINDOW DONE piper=0 e3=- gpu_idle=yes`. Every step rc 0, no
  retries, no reboot (up 10 days), no Xid in the kernel log, GPU max 83 °C. Logs in
  `results/piper_queue/push/queue_20261207_173144/` (`queue_20261207_173119/` is the preflight-only run before it).

## 1. The data and the two runs

`~/piper_datasets/push_pot`, recorded Mon 7 Dec 15:45–17:14 on table2: 120 demos with the gripper shut throughout.
Registered in `bc9751b`:
- episode 49 is left out (cut off mid-push);
- 10 held out by carrot's rule, fixed before training: raw 5, 16, 27, 38, 60, 71, 82, 93, 104, 115 (every 11th from 5,
  49 dropped);
- 109 train, 17,037 trimmed training frames.

Both runs use the shift8 recipe (daylight 0.3, shadows 0.5 with the table2 maps at share 0.5, 8 px shift, AMP) and
36,200 steps: one stage of the curriculum at steps factor 1 (~100 passes over push's frames would be 26,700, rounded up
to a whole stage; sausage had 2 × 36,200).

| | **Push alone** | **GPM e999, stage 3** |
|---|---|---|
| Run | `results/piper_push/shift8/single__piper__push_pot_trim2_ho10_336__seed0` | `results/piper_cl/piper_grape_carrot_sausage_push__gpm_projected_adam_e999__seed0` |
| Start | pretrained encoders, the rest new (gate0) | e999's `stage2.pt` (`3da1c3e86bf97c31…`, 25 of 30 on the arm on 7 Dec), its three memories restored |
| Stats | push's own (§6) | grape's, frozen |
| Checkpoint | `checkpoints/final.pt` (`caea737edd30bcdf…`) | `checkpoints/stage3.pt` (`b76f9d1cdd88453f…`) |
| Time | 17:31–23:02, 5 h 31 min | 23:02–04:44; training 5 h 39 min (0.56 s/step), then the memory capture |

The checks then ran 04:44–05:16 (32 min). The plan estimated 12.5 h for the whole queue; it took 11.7 h.

## 2. Push on its 10 held-out demos

Joint MAE over the 8 executed ticks (rad). "Last command" = holding the last command, the baseline.

| Scene (raw) | 5 | 16 | 27 | 38 | 60 | 71 | 82 | 93 | 104 | 115 | **All** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Push alone | 0.0400 | 0.0430 | 0.0402 | 0.0452 | 0.0404 | 0.0407 | 0.0305 | 0.0656 | 0.0336 | 0.0445 | **0.0433** |
| GPM stage 3 | 0.0330 | 0.0336 | 0.0417 | 0.0362 | 0.0380 | 0.0363 | 0.0317 | 0.0557 | 0.0307 | 0.0323 | **0.0374** |
| Last command | 0.0499 | 0.0354 | 0.0565 | 0.0634 | 0.0569 | 0.0434 | 0.0548 | 0.0553 | 0.0511 | 0.0513 | 0.0509 |

- **GPM is lower on 8 of 10 scenes** (not on 27 and 82). Push alone is above the baseline on 16 and 93; GPM on 93
  only (0.0557 against 0.0553). 93 is the worst scene for both.
- **On the training episodes it is the other way round:** push alone 0.0082, GPM 0.0133. So push alone fits its demos
  more closely (5.3× its held-out error, against GPM's 2.8×). GPM, like carrot on 1 Dec, started from a policy already
  fitted to this table, arm and cameras; that this explains the held-out gap is untested.
- **Push is the furthest from its baseline of the four tasks, offline:** push alone at 0.85 of holding the last
  command, GPM at 0.73; sausage alone 0.62 (0.0254 / 0.0413), carrot alone 0.63 (0.0293 / 0.0468), the F1 grape model
  0.67 (0.0278 / 0.0417). Whether a push tolerates path error better than a pick and place does is for the arm.
- **Relit** (`front_maps_wrist`): no change from clean light (alone 0.0426, GPM 0.0373); the first moving chunk points
  the recording's way in every scene (plausible reach 1.00; reach cosine 0.89 and 0.88). The release and opening
  measures do not apply (the gripper never opens).
- **Gripper:** push alone 0.00 mm, GPM 0.11 mm (the demos never open).

## 3. The earlier tasks, before push (e999 `stage2.pt`) → after push (`stage3.pt`)

Each task's 10 held-out demos (the scenes of the 7 Dec arm session), joint MAE over the executed ticks.

| | Sausage | Carrot | Grape |
|---|---|---|---|
| Joint MAE (rad) | 0.0243 → **0.0323** (+33 %) | 0.0275 → 0.0312 (+13 %) | 0.0303 → 0.0327 (+8 %) |
| Scenes worse | **10 of 10** (rise up to 0.0128) | 8 of 10 (up to 0.0078) | 9 of 10 (up to 0.0056) |
| Gripper MAE (mm) | 5.11 → 5.63 | 5.80 → 5.34 | 7.07 → 7.34 |
| Training episodes 0–9, joint | 0.0095 → **0.0251** (last command 0.0308) | 0.0128 → 0.0211 | 0.0183 → 0.0233 |
| Last command (held out) | 0.0413 | 0.0468 | 0.0417 |
| Reference | sausage alone 0.0254 / 4.88 mm | carrot alone 0.0293 | F1 grape model 0.0278 |

- **Sausage after push is worse than sausage alone on all 10 scenes** (alone 0.0181–0.0325, stage 3 0.0253–0.0415).
  Before push, e999 was below sausage alone (0.0243 against 0.0254). On its training episodes it lost most of its fit
  (2.6×), close to holding the last command.
- Carrot and grape are now above their single-task references (carrot alone 0.0293, the F1 grape model 0.0278) and
  still well below holding the last command. Before push, carrot was below its reference and grape already above.

**Relit** (`front_maps_wrist`, before → after):

| | Sausage | Carrot | Grape |
|---|---|---|---|
| Approach MAE | 0.021 → 0.026 | 0.021 → 0.025 | 0.022 → 0.026 |
| Plausible reach | **0.94 → 0.72** | **0.89 → 0.71** | 0.62 → 0.59 |
| Reach cosine | 0.74 → 0.61 | 0.78 → 0.52 | 0.50 → 0.47 |
| Opening recall / deferred | 0.58 / 0.35 → 0.54 / 0.19 | 0.72 / 0.28 → 0.62 / 0.29 | 0.41 / 0.40 → 0.40 / 0.31 |
| Release recall / premature | 1.00 / 0.07 → 0.98 / 0.04 | **0.89 / 0.00 → 0.79 / 0.00** | 1.00 / 0.11 → 1.00 / 0.07 |

Sausage alone, for reference: plausible reach 0.82, reach cosine 0.75, release recall 1.00.

**Grape's start check** (the 24 Nov grape rollouts replayed, grape's instruction): leaves home within 2 s in every
rollout under sun, transition and demo light (before push: transition 0.94). No start check ran for push or sausage:
`piper_start_check.py` replays grape's scenes, so it would measure another task's scenes. **The e99/e999 sausage start
numbers in `runs/2026-12-07_piper_e999_rollouts.md` §1 have the same flaw.**

## 4. The release pair check, stage 2 → stage 3 ("after push")

`piper_release_check.py pair`, 16 seeds per input; `release_check/pair.json`. Each request's release is classed as
executed (within the 8 executed ticks), late, never or early only. The check exits 0 when it reads "deferral worse",
so these readings are from the JSON.

| Inputs | Executed | Late | Never | Paired: executed | Paired: late → never minus never → late | Reading |
|---|---|---|---|---|---|---|
| Grape, logged arm requests 2 Dec (9 scenes, 335) | 0.16 → 0.16 | 0.63 → 0.47 | **0.21 → 0.38** | −0.01 [−0.04, +0.01] | **+0.17 [+0.08, +0.28]** | deferral worse |
| Grape, logged arm requests 30 Nov (10 scenes, 184) | 0.55 → 0.52 | 0.28 → 0.24 | 0.16 → 0.24 | −0.03 [−0.09, +0.01] | +0.08 [+0.02, +0.15] | deferral worse |
| Grape, held-out demos (10) | 0.70 → 0.72 | 0.25 → 0.17 | 0.05 → 0.10 | +0.02 [−0.02, +0.07] | +0.06 [0.00, +0.16] | not worse |
| **Carrot, held-out demos (10)** | **0.33 → 0.27** | 0.31 → 0.34 | 0.35 → 0.39 | **−0.06 [−0.13, −0.01]** | +0.04 [+0.00, +0.07] | **deferral worse** |

- **Carrot's release moved later:** the planned opening starts 0.68 ticks later [+0.03, +1.54] (grape's demos: −0.02
  [−0.67, +0.58]).
- **On grape's logged arm requests the executed share did not change;** what moved is late releases becoming never.
  The 2 Dec requests are the slow-release session (`runs/2026-12-02_piper_grape_retention.md`), where GPM before
  sausage waited 10–38 s or held to the limit.
- Sausage's two releases are not covered by the pair check; they are left to the arm (as planned).

## 5. The probe and the memory

**Probe** (a fixed batch of 64 training windows per earlier task, every 1,000 push steps; in-sample):

| Step | 0 | 8,000 | 16,000 | 24,000 | 32,000 | 36,000 |
|---|---|---|---|---|---|---|
| Sausage | 0.030 | 0.073 | 0.095 | 0.110 | 0.115 | **0.115 (3.8×)** |
| Carrot | 0.039 | 0.067 | 0.076 | 0.082 | 0.084 | 0.084 (2.2×) |
| Grape | 0.187 | 0.194 | 0.207 | 0.211 | 0.215 | 0.216 (1.16×) |

All three rise through training and level off only in the cosine tail. (Grape's probe starts high: it rose 7.4× under
carrot on 1 Dec, mostly lost fit to its training demos.)

**Memory** (`method/gpm_logs_task3.json`):
- **Push's inputs lie almost wholly inside the memory already:** median 99.7 % of push's input energy over the 91
  layers (min 99.35 %); in the same run sausage's was 99.3 % and carrot's 93.7 %. The share of push's gradient inside
  the memory, before projection, was median 0.997 at the end of training. So push was learned in the last fraction of
  a percent of the input space.
- **The projection held:** max residual 0.11 of the bound over the 91 layers.
- **Fill after extending at 0.999 with push:** mean 0.838 → 0.854; layers at ≥ 90 %: 58 → 59; 2 layers exhausted.
  This matters only for a fifth task.
- **Where the earlier tasks' drift comes from is not measured.** The projection protects each memory at 0.999 of the
  energy captured when it was built; a check like 5 Dec's (`piper_release_check.py memory`, `bb328f5`, carrot after
  sausage: a general leak, not a release-specific one) has not been run for sausage after push.

## 6. Before the arm: push alone's gripper input

Push alone's `stats.json` has the gripper at mean 0, std 0, min 0, max 0, in both state and action: the gripper reads
0 in every recorded frame. The std is clamped to `MIN_STD` = 1e-6 at use (`flowcl/data/stats.py:35, 64`), so the
served gripper input is the reading divided by 1e-6: **a reading of 0.1 mm becomes 100**, far outside anything it
was trained on. A shut gripper read exactly 0 on this robot while recording, so it should read 0 again, but **check the
gripper state in the first push-alone requests** (the request logs in `results/piper_serve/`). The gripper action is
0 + 1e-6 × the prediction: push alone always commands the gripper shut, as in the demos. The GPM model uses grape's
stats and is not affected. Any fix would be a change on the policy side, after the fact, so it would need its own
decision (the zero-shot rule forbids changes on the robot side).

## 7. What it shows, and what not

- **Shown, offline:**
  - both models learned push; on its held-out demos GPM's error is lower than push alone's on 8 of 10 scenes;
  - push is the hardest of the four tasks by this measure (0.73–0.85 of holding the last command, against 0.62–0.67);
  - training on push moved all three earlier tasks under GPM e999, by task: sausage (the most recent task) on all 10
    scenes, to worse than sausage alone; carrot on 8, with a later release on its held-out demos; grape on 9, its
    release not worse on its demos but late releases turning into none on its logged arm requests;
  - the GPM mechanics behaved as designed (projection residuals within bound, memory extended, resume pinned by hash).
- **Not shown:**
  - anything on the arm: e999 `stage2.pt`'s offline numbers were close to its references, and it placed 25 of 30.
    How much of this offline drift the arm shows is the open question;
  - forgetting caused by GPM's choices rather than by push itself: no seq_ft contrast, one seed, one threshold;
  - why sausage drifts most (most recent task, its memory or the overlap with push's inputs: not measured);
  - whether push alone's gripper input is safe on the robot (§6).

## 8. Next: the arm session (as planned on 7 Dec)

- **Push** on its 10 held-out scenes: push alone against GPM `stage3.pt` (push is `stage3.pt`'s own task, so no
  `--task`). First check push alone's gripper reading (§6).
- **Sausage** on its 10 held-out scenes with `stage3.pt` (`--task sausage_pan_lid_trim2_ho10_336`), against e999
  `stage2.pt` on 7 Dec (8 of 10; lid hold median 6.5 s, partial openings on 6 of 9 lids) and sausage alone (9 of 10).
- Carrot and grape with `stage3.pt` if time allows: offline, the pair check reads later carrot releases, and more
  never-released requests on grape's logged arm observations.
- Afterwards: memory notes, the Wasabi backup re-run; HF upload of `push_pot` only on the user's yes.

## 9. Files

```
results/piper_queue/push/queue_20261207_173144/
  queue.log, check_resume.log, gpu.csv
  train_alone.log, train_gpm.log
  offline_*.log, relight_*.log, start_gpm_grape.log, release_pair.log
results/piper_push/shift8/single__piper__push_pot_trim2_ho10_336__seed0/
  checkpoints/final.pt (+ step_015000.pt, step_030000.pt), stats.json
  offline_check.json, relight_check.json
results/piper_cl/piper_grape_carrot_sausage_push__gpm_projected_adam_e999__seed0/
  checkpoints/stage3.pt, resume.json, stats.json
  offline_check_{push,sausage,carrot,grape}.json, relight_check_{push,sausage,carrot,grape}.json
  start_check_grape.json, release_check/pair.json
  train/stage3_record.json, train/stage3_probes.json
  method/memory_task3.pt, method/gpm_logs_task3.json
results/gpu_window/logs/window_20261207_173143/window.log
```
