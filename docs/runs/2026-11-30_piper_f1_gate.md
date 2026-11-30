# Piper F1 single-task proof gate (Mon 30 Nov): plus45_shift8 placed the grape on 9 of the 10 held-out scenes, first run per scene, with a cycle of at most 3 min 12 s, so the gate passes on success and cycle time; the one failure (69) carried the grape to the plate and never released it

**Status: thesis plan F1, the single-task proof gate** (`thesis_plan.md`, Workstream F; `status.md` §3). The user ran
the arm; Claude checked the logs and the frames afterwards, without relying on the annotations alone. The six runs of
the first session are analysed in `runs/2026-11-30_piper_weekend_rollouts.md`; this record adds the second session
(16:45–16:55), the run on scene 73 (17:00) and the gate.
- **Zero-shot:** replan 8, blending off in every run (`execute_k` 8, `blend_s` 0).
- **Code:** flowcl `1b13254` on `piper-table2` and `main`; PiperStudio `0fbe50b`, clean.
- **Logs:** `results/piper_rollouts/2026-11-30/` (second session: 164519–165419; scene 73: 170042). Diag outputs in
  its `diag/`: `front_strips_3.jpg` (164519–170042), `end_crops_2.jpg`, `ep73_start_end_wrist.jpg`; `scenes.txt`,
  `outcomes.txt`, `phases.txt` cover all 24 rollouts of the day.

## 1. The gate, as fixed before the second session

Fixed in this conversation at about 16:30, after the first session and before any of these runs:
- **Policy:** plus45_shift8 (`results/piper_weekend/plus45_shift8/single__piper__new_grape_plus_trim2_ho10_336__seed0`,
  `8d57cfa56a38ae46…`), the recipe the pre-registered rule picked on 28 Nov, before any arm run.
- **Initial conditions:** the 10 held-out new_grape episodes (3, 7, 16, 23, 28, 34, 64, 69, 70, 73), fixed on 24 Nov
  before training, each set up from the recorded first frame. One run per scene; **the first run on each scene
  counts**, and every such run counts. The six from 15:33–16:08 count as they are (shift8 was not chosen on them).
- **Pass:** ≥ 6 of 10 placed and an episode cycle (execution, reset, annotation) ≤ 4 min, from the logs. The first
  session's 6 of 6 already met the success threshold, so the second session could not fail it.

## 2. What ran

| Run | Logged | Scene by image | Outcome (logs and frames) | Annotation |
|---|---|---|---|---|
| 164519 | ep 7 | ep 7 (5 px) | **placed** at 11.5 s; close z 101, held 50 mm | placed |
| 164829 | ep 23 | ep 23 (6 px) | **placed** at 27.0 s, after 16 s at the plate (x 507–512, z 112–117) with the gripper shut | placed |
| 165022 | ep 69 | ep 69 (2 px) | **not placed:** grasped at 8.6 s (z 101, 48.6 mm), carried it to the plate by the base and held it there, z 110–119, for 46 s; commanded opening never above 0.5 mm; time limit | lifted, not placed |
| 165237 | ep 69 | ep 69 (4 px) | (second try, not counted) **placed** at 29.8 s, after 18 s at the same spot with sub-release twitches (12–18 mm) | placed |
| 165419 | ep 70 | ep 70 (7 px) | (second shift8 run on 70, not counted) **placed** at 15.3 s | placed |
| 170042 | ep 73 | ep 73 (2 px) | **placed** at 12.0 s; closed higher than the others (z 113), held 53 mm | placed |

- **Scene 73 first, by mistake, became a second run on 70** (165419: its first frame matches episode 70 within 7 px,
  the next-nearest episode 58 px away). The user noticed and ran 73 at 17:00. The repeat of 70 is reported, not counted.
- The annotations agree with the traces and the last frames in all six runs.
- **Light:** the notes say "no sun"; the session ran after sunset, under the room lights. The whole-table measures
  stay inside the demos' range (grey 151–153, ramp residual 0.048–0.049, sharp-edge share 0.001).
- **Execution:** no failed inference; latency p50 59–61 ms, max 119 ms; limiter 3.6–13.5 % of ticks.

## 3. The gate

| Criterion | Result | |
|---|---|---|
| ≥ 6 of 10 placed (first run per scene) | **9 of 10**: 3, 7, 16, 23, 28, 34, 64, 70, 73 placed; 69 not (the placed second try does not count) | **pass** |
| Episode cycle ≤ 4 min | start to next start, both sessions (model switches included in the first): median 1 min 53 s and 2 min 4 s, max 3 min 12 s (after a 60 s timeout) | **pass** |
| Open-loop replay of 3 demos within the F0 tolerances (RMSE 0.02, max 0.05 rad, lag 1 tick, limiter 1 %) | three complete replays pass, all at lag 0: milk ep 20 and grape ep 10 (3 Nov, first table), new_grape ep 10 (24 Nov, this table; RMSE ≤ 0.0045, max ≤ 0.0121 rad). The first replay (sausage, 2 Nov) failed max and limiter before the executor fixes. Only one is on the current table | pass, with that caveat |
| Action and observation statistics recorded and matching F0 | `stats.json` is written per run; the match with the F0 inspection (`runs/2026-11-01_piper_f1_prep.md`) is not re-checked here | not re-checked |

Every shift8 rollout so far, counted or not: **11 of 12 placed**, every grasp on the first close, at z 99–105 mm
(73: 113 mm).

## 4. What it shows, and what not

- **The pipeline works end to end on this arm:** recorded demos → training → a policy that places the grape on unseen
  layouts in 9 of 10, executed as predicted. That is what the gate asks before F2.
- **The one failure is a release, not a grasp.** On 69 shift8 carried the grape to the plate by the base and never
  opened, as B did on 70 on Friday. On the two longest carries (23, and 69's second try) it held the grape about 21 s
  before releasing, 16–18 s of it at the plate, against 5–9 s of holding on the other scenes. The relight check's release recall (1.00 on 69 and 70) does not see this:
  it is closed-loop.
- **The gate's own wording:** ~15 demos of one task; this policy has 114. The gate tests the pipeline, not data
  efficiency.
- **Not shown:** sun or stripes, a second seed, more than one run per scene.

## 5. Open

- Optionally two more replays on this table, if the gate is read as three on the current setup.
- Then F2: three tasks, one of them bimanual, about 50 demos each.
