# Piper on the arm (Wed 16 Dec): replay (20 % of each earlier task's demos) after grape → carrot → sausage placed 23 of 30 on the three tasks' held-out scenes (sausage 8, carrot 9, grape 6; 21 by first runs) against GPM e999's 25, LoRA's 15 and seq_ft's 13. Its model after carrot placed 7 of 10 grapes and 10 of 10 carrots

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). The arm session of the replay reference for
the forward three-task design: its final model on all three tasks, then its model after carrot (`stage1.pt`) on grape
and carrot (§7), as for seq_ft on 14 Dec and LoRA earlier today (`runs/2026-12-14_piper_seqft_arm.md`,
`runs/2026-12-16_piper_lora_arm.md`). The user ran the arm. Claude checked every run afterwards from its logs and
frames, not only from the forms, at the user's request.
- **Replay stores old data, so it is a reference, not a candidate method.** It is not LIBERO's upper bound either; that
  is joint multitask training, which has not been run on Piper.
- **Light:** no sun on the table, as in e999's and seq_ft's sessions, apart from faint streaks in the first sausage runs
  (§8). LoRA ran in sun.
- **Zero-shot:** replan 8 and blending off in every run (`execute_k` 8, `blend_s` 0). No robot-side action changes.
  PiperStudio's limits are as in its config; 60 s per run.
- **Code:** flowcl `04f8629` on `piper-table2`. PiperStudio `0fbe50b`, clean (`dirty: false` in all 52 runs).
- **Serving:** by hand with `scripts/hw/serve_piper.py` in tmux, one server at a time (`replay_sausage`, `replay_carrot`,
  `replay_grape`, `replay_s1_grape`, `replay_s1_carrot`). Each checkpoint's own last task was served with the defaults,
  the earlier tasks with `--task`.
- **Logs:** `results/piper_rollouts/2026-12-16/` (copied from `~/piper_rollouts/2026-12-16`; the 52 runs from 15:21 on).
  Checks are in `diag/replay/` (§11).

## 1. The model

- **Run:** `results/piper_cl/piper_grape_carrot_sausage__replay_p20__seed0`, `stage2.pt` sha256 `0f900d6f1d6ead3d…`.
  Training and offline checks: `runs/2026-12-16_piper_lora_replay_offline.md`.
- **Path:** e999's, seq_ft's and LoRA's. Grape is the F1 grape model, adopted untrained; then carrot (36,200 steps) and
  sausage (72,400).
- **Buffer:** the first 20 % of each finished task's training demos: 23 of grape's 114, 21 of carrot's 103. Half of each
  batch comes from it. **None of the 23 grape demos is from `new_grape_2`**, which was recorded for the layouts of
  held-out 28, 69 and 70.
- **Held-out offline error after sausage** (joint MAE, rad; replay / e999): grape 0.0286 / 0.0303, carrot
  0.0291 / 0.0275, sausage 0.0237 / 0.0243. The two could not be told apart on any task.
- **Predicted before the session** (Claude, from the offline checks): within 3 scenes of e999's 25 in total, with slow or
  missing releases on grape and carrot as the weak point. How it came out is in §6.

## 2. The session, as set before the runs

- **Initial conditions:** each task's 10 held-out episodes, set from the recorded first frame on the Policy tab. They
  are the scenes of e999, seq_ft and LoRA, so the comparison is scene by scene. None is fresh:
  - sausage 20, 21, 40, 65, 76, 78, 93, 102, 107, 115;
  - carrot 5, 16, 27, 38, 49, 60, 71, 82, 93, 104;
  - grape 3, 7, 16, 23, 28, 34, 64, 69, 70, 73.
- **Order (blocked):** `stage2.pt`: sausage 15:21–15:33, carrot 15:35–15:52, grape 15:55–16:15. Then `stage1.pt`:
  grape 16:20–16:33, carrot 16:35–16:44.
- **Counting:** as on 7, 11 and 14 Dec. One run per scene, and the first run on each scene counts. Sausage needs both
  steps; the carrot must be in the pot and the grape on the plate. An object still held when the run ends does not
  count.
- **Two exceptions, the user's decisions, both on `stage2.pt` and grape: 73 and 23 are counted by their second runs**
  ("use second 73 as result"; for 23, "Use the second run"). Both were decided after the first runs had failed:
  - **73's first run finished by itself** and left the grape leaning on the plate's rim, mostly on the table.
  - **23's first run was stopped from the Policy tab at 12.8 s**, after the gripper had squeezed the grape out toward the
    arm's base. On 14 Dec a seq_ft carrot run stopped this way was counted as a failure, and its rerun was not used.
  - So **this record gives both scores: 23 of 30 as counted, 21 by first runs.** No other model's final score in this
    comparison uses a rerun.

## 3. Sausage (the checkpoint's own task, served with the defaults), 15:21–15:33

What each close landed on (`replay/sausage/grasp_targets.txt`): the sausage held at 38–39 mm, the lid's knob at about
20 mm, an empty close at 0.

| Run | Scene | Run time | Sausage grasp (held) | Into the pan | Lid grasp | Lid on | What happened |
|---|---|---|---|---|---|---|---|
| 152106 | 20 | 36.0 s | 13.8 s (38 mm) | ✓ | 25.8 s | ✓ | |
| 152254 | 21 | 29.4 s | 7.9 s (39) | ✓ | 20.5 s | ✓ | |
| 152402 | 40 | 21.8 s | 4.8 s (39) | ✓ | 13.9 s | ✓ | |
| 152512 | 65 | 25.3 s | 6.2 s (39) | ✓ | 16.5 s | ✓ | |
| 152619 | 76 | 60.0 s (limit) | 4.4 s (39) | ✓ | 15.1 s | ✗ | **held the lid over the pan** from about 22 s to the limit; opened to 28 mm for a moment at 33 s and gripped the knob again |
| 152806 | 78 | 29.9 s | 4.6 s (39) | ✓ | 20.8 s | ✓ | |
| 152915 | 93 | 26.0 s | 7.1 s (39) | ✓ | 16.4 s | ✓ | |
| 153021 | 102 | 25.0 s | 6.5 s (39) | ✓ | 18.3 s | ✓ | |
| 153127 | 107 | 60.0 s (limit) | 4.9 s (39) | ✓ | never | ✗ | **ten closes at the lid** from 14.2 s, none holding the knob (0–13 mm) |
| 153306 | 115 | 24.9 s | 5.7 s (39) | ✓ | 16.8 s | ✓ | |

**Success 8 of 10** (forms and frames agree). The sausage reached the pan in all 10. Successes took 22–36 s.

| Scene | Sausage alone, 7 Dec | e999, 7 Dec | seq_ft, 14 Dec | LoRA, today (sun) | **Replay, today** |
|---|---|---|---|---|---|
| 20 | ✓ | ✓ | ✗ | ✓ | ✓ |
| 40 | ✓ | ✗ | ✓ | ✓ | ✓ |
| 76 | ✗ | ✗ | ✗ | ✓ | ✗ lid held over the pan |
| 107 | ✓ | ✓ | ✓ | ✗ | ✗ knob never held |
| 21, 65, 78, 102 | ✓ | ✓ | ✓ | ✗ | ✓ |
| 93, 115 | ✓ | ✓ | ✓ | ✓ | ✓ |
| **Success** | **9 / 10** | **8 / 10** | **8 / 10** | **5 / 10** | **8 / 10** |

- **Both failures were in the lid step.** 76 failed as it did for the sausage-alone model and seq_ft; 107 as it did for
  LoRA earlier today.

## 4. Carrot (served with `--task carrot_pot_trim2_ho10_336`), 15:35–15:52

Measures as on 14 Dec (`pick_place_events.py`, `carrot/all_closes.py`).

| Run | Scene | Run time | Grasp (held) | Release: time, z | Placed | What happened |
|---|---|---|---|---|---|---|
| 153537 | 5 | 16.1 s | 5.9 s (40 mm) | about 14 s, 182 mm | ✓ | |
| 153632 | 16 | 15.0 s | 5.6 s (40) | 10.9 s, 164 | ✓ | |
| 153727 | 27 | 14.4 s | 5.4 s (40) | 10.5 s, 162 | ✓ | not annotated; the carrot is in the pot in the frames |
| 153814 | 38 | 19.3 s | 6.8 s (40) | 15.3 s, 179 | ✓ | |
| 153910 | 49 | 15.0 s | 5.9 s (40) | 10.3 s, 177 | ✓ | |
| 154000 | 60 | 20.7 s | 7.3 s (40) | 12.9 s, 156 | ✓ | |
| 154338 | 71 | 24.3 s | 6.1 s (40) | 20.9 s, 170 | ✓ | 12 s at the pot, the command opening briefly and closing again many times |
| 154434 | 82 | 60.0 s (limit) | 24.2 and 35.5 s (**0**) | — | ✗ | came down open in front of the carrot and stayed there until 24 s; closed on nothing twice, then shut to the limit |
| 155143 | 93 | 17.8 s | 5.8 s (39) | about 13 s, 166 | ✓ | |
| 155239 | 104 | 15.9 s | 6.4 s (40) | 11.3 s, 186 | ✓ | |

**Placed 9 of 10** (the forms give 8, with 27 not annotated; they agree with the frames on the other nine).
- **The one failure is at the grasp.** The reverse GPM model failed 82 in the same way on 11 Dec, hovering open over the
  carrot.
- **Every carrot it picked up was released into the pot** (9 of 9), at 156–186 mm, around the demos' 168–179 mm. seq_ft
  and LoRA released lower (141–155 and 136–152).

| | Carrot alone, 2 Dec | e999, 7 Dec | seq_ft, 14 Dec | LoRA, today (sun) | **Replay, today** |
|---|---|---|---|---|---|
| Placed | 10 / 10 | 9 / 10 (27 held) | 5 / 10 | 4 / 10 | **9 / 10** (82 never grasped) |

## 5. Grape (served with `--task new_grape_plus_trim2_ho10_336`), 15:55–16:15

| Run | Scene | Run time | Grasp (held) | Release: time, z | Placed | What happened |
|---|---|---|---|---|---|---|
| 155501 | 3 | 16.9 s | 5.4 s (50 mm) | 12.1 s, 122 mm | ✓ | |
| 155554 | 7 | 17.2 s | 5.9 s (51) | 12.3 s, 117 | ✓ | |
| 155700 | 16 | 22.6 s | 6.8 s (50) | 16.1 s, 123 | ✓ | waited 7 s at the plate |
| 155902 | 23 | 12.8 s (stopped from the tab) | 6.5 s, squeezed out | — | ✗ | the grape shot out of the jaws toward the arm's base; **not counted** (the user's decision); not annotated |
| 155939 | 23, rerun | 27.4 s | 10.4 s (50), after an empty close at 6.6 s | about 22 s, 114 | ✓ | **counted** |
| 160036 | 28 | 60.0 s (limit) | eleven closes, 0–9 mm | — | ✗ | closed short of the grape at 6.4 s, then worked at the plate beside it; the grape stayed on the table |
| 160235 | 34 | 59.3 s | 7.0 s (50) | **54.5 s**, 118 | ✓ | **waited 45 s at the plate** |
| 160408 | 64 | 60.0 s (limit) | 5.3 s (53) | **never** | ✗ | held over the plate, z 125, to the limit; the command never opened above 6 mm |
| 160545 | 69 | 24.4 s | three closes, 0–9 mm | — | ✗ | pushed the grape to the corner of the table and went home |
| 160642 | 70 | 60.0 s (limit) | 6.1 s (51) | **never** | ✗ | held over the plate's edge, z 116; the command opened seven times, to 44 mm at most, narrower than the grape |
| 160851 | 73 | 15.6 s | 7.0 s (51) | 11.3 s, 122 | ✗ | let go at the rim; the grape ended mostly on the table; **not counted** (the user's decision); not annotated |
| 161517 | 73, rerun | 14.4 s | 7.8 s (66) | 11.1 s, 139 | ✓ | **counted** |

**Placed 6 of 10 as counted, 4 of 10 by first runs** (forms and frames agree on every annotated run).
- **The failures split evenly:** two never grasped the grape (28, 69) and two never let go (64, 70).
- **All three layouts missing from the buffer failed** (28, 69, 70). They are hard for other models too: e999 failed 69
  and 70, and the single-task grape model 69. So this does not show that the buffer's choice caused it.
- **The rim** (`replay/rim_check.jpg`): 73's first run is the only one where the grape ended mostly off the plate. LoRA's
  28 and 73 and replay's 34, counted as placed, lie inside it or slightly over its edge.

| | F1 grape model (shift8), 30 Nov | e999, 7 Dec | seq_ft, 14 Dec | LoRA, today (sun) | **Replay, today** |
|---|---|---|---|---|---|
| Placed | 9 / 10 | 8 / 10 | 0 / 10 | 6 / 10 | **6 / 10** (4 by first runs) |

## 6. The three tasks together

| Model after grape → carrot → sausage | Stores old demos | Light | Sausage | Carrot | Grape | **Total** |
|---|---|---|---|---|---|---|
| GPM e999, 7 Dec | no | no sun | 8 | 9 | 8 | **25 / 30** |
| **Replay, 20 %, today** | **yes** | no sun | 8 | 9 | 6 (4) | **23 / 30** (21 by first runs) |
| LoRA, today | no | **sun** | 5 | 4 | 6 | **15 / 30** |
| seq_ft, 14 Dec | no | no sun | 8 | 5 | 0 | **13 / 30** |

Replay against each model, totals by Fisher's exact test and scenes by exact McNemar:

| Against | As counted (23) | Scenes only replay placed / only the other | By first runs (21) |
|---|---|---|---|
| GPM e999 | p = 0.75 | 2 / 4, p = 0.69 | p = 0.36; 2 / 6, p = 0.29 |
| LoRA | p = 0.06 | 12 / 4, p = 0.08 | p = 0.19; 11 / 5, p = 0.21 |
| seq_ft | p = 0.017 | 12 / 2, p = 0.013 | p = 0.07; 10 / 2, p = 0.04 |

- **Replay and e999 cannot be told apart on these 30 scenes.** They are level on sausage and carrot; on grape e999
  placed 28 and 64, which replay missed (by first runs also 23 and 73).
- **The prediction (§1) held for the total as counted** (2 scenes below e999; 4 by first runs). The weak point was half
  right: on grape two of four failures were missing releases, and one success waited 45 s. Carrot's releases were fine.

## 7. The model after carrot (`stage1.pt`), 16:20–16:44

`results/piper_cl/piper_grape_carrot__replay_p20__seed0/checkpoints/stage1.pt` (`50ea310ba6c368b2…`): grape adopted, then
carrot with grape's buffer; sausage not yet learned.

**Grape (served with `--task new_grape_plus_trim2_ho10_336`), 16:20–16:33**

| Run | Scene | Run time | Grasp (held) | Release: time, z | Placed | What happened |
|---|---|---|---|---|---|---|
| 162052 | 3 | 17.9 s | 5.6 s (57 mm) | 13.4 s, 130 mm | ✓ | |
| 162143 | 7 | 16.4 s | 5.4 s (52) | 12.3 s, 120 | ✓ | |
| 162239 | 16 | 41.8 s | 5.1 s (51) | **36.7 s**, 119 | ✓ | waited 30 s at the plate |
| 162433 | 23 | 19.5 s | 6.5 s (51) | 14.5 s, 128 | ✓ | |
| 162529 | 28 | 51.7 s | 40.9 s (55) | 46 s, 112 | ✓ | went to the plate with nothing at first, then came back for the grape |
| 162653 | 34 | 60.0 s (limit) | 6.7 s (50) | **never** | ✗ | held over the plate, z 120; the command opened to 50 mm at most, the grape's width |
| 162831 | 64 | 15.2 s | 6.0 s (50) | 11.5 s, 128 | ✓ | |
| 162919 | 69 | 60.0 s (limit) | 6.3 s (41) | **never** | ✗ | held over the plate's edge, z 132 |
| 163058 | 70 | 60.0 s (limit) | 5.9 s (47) | **never** | ✗ | held over the plate's edge, z 127 |
| 163240 | 73 | 16.1 s | 6.4 s (51) | 12.3 s, 124 | ✓ | |

**Placed 7 of 10**, one run per scene (forms and frames agree). It grasped the grape in all 10; **all three failures are
releases that never came.**

**Carrot (its own task, served with the defaults), 16:35–16:44**

**Placed 10 of 10**, one run per scene, in 15.3–21.6 s. The grasp came at 5.4–7.2 s (39–40 mm), the release at 10–16 s and
166–179 mm, after 1.8–8.1 s at the pot (27 the longest). Run 163519 (scene 5) is not annotated; the frames show the carrot
in the pot.

**After carrot and after sausage, on the same scenes**

| Model | Grape after carrot | Grape after sausage | Carrot after carrot | Carrot after sausage |
|---|---|---|---|---|
| GPM (e99, 2 Dec → e999, 7 Dec) | 8 / 10 | 8 / 10 | 9 / 10 | 9 / 10 |
| **Replay, today** | **7 / 10** | **6 / 10** (4) | **10 / 10** | **9 / 10** |
| LoRA, today (sun) | 5 / 10 (4) | 6 / 10 | 8 / 10 | 4 / 10 |
| seq_ft, 14 Dec | 1 / 10 | 0 / 10 | 10 / 10 (9) | 5 / 10 |

In brackets: by first runs, where a rerun was counted.
- **Replay and GPM lose at most one scene per task across sausage's stage as counted.** By first runs replay loses three
  grapes (7 → 4).
- **Holding the grape over the plate after carrot is common to all four models:** GPM 2 scenes, replay 3, LoRA 4, seq_ft
  5 of its 10.

## 8. Checks

- **Model and task, every run:** each run's meta holds the served checkpoint's sha256 (`0f900d6f1d6e…` in the 32
  `stage2.pt` runs, `50ea310ba6c3…` in the 20 `stage1.pt` runs) and its task. All 52 were held-out scenes.
- **Scenes:** the objects are in place in all 52 (by eye on the scene sheets). Each first frame differs from its demo's by
  3.4–9.0 grey levels (`scene_diff.txt`), as on 14 Dec (2.8–8.6); LoRA's sun runs differed by 8–18.
- **Light:** on grape's table the ramp residual is 0.044–0.049 in all 22 runs, at the level of the demos (0.045–0.052) and of
  every earlier session without sun; LoRA's runs had 0.071–0.081 (`light_sessions.txt`). The first sausage runs show faint
  streaks near the arm and sunlight on the wall.
- **Outcomes against the forms:** all 52 checked against the event logs and the frames. Every annotated result agrees.
  Four runs are not annotated: carrot 27 and `stage1.pt`'s carrot 5 (placed), and the first runs of grape 23 and 73 (not
  placed). The forms tick "in pot" but not success on the held grapes.
- **Safety stops: none in 52 runs**, as for seq_ft. LoRA had 10 in 52 earlier today, in sun.
- **Execution:** no request failed; 8 still in flight when a run ended were discarded. Latency p50 was 58.4–61.9 ms; the
  max was 110–119 ms in the first run after each server start and ≤ 82.9 ms otherwise. The limiter acted on 1.9–14.5 % of
  ticks.
- **Ends:** back at the start pose 42, the 60 s limit 9, stopped from the Policy tab 1.

## 9. What it shows, and what not

- **Shown:**
  - **Replay keeps all three tasks:** 23 of 30 as counted (21 by first runs), against seq_ft's 13 in the same light.
  - **GPM e999 reaches replay's level without storing any demos** (25 against 23). With 30 scenes, a real gap of a few
    scenes in either direction would not show.
  - **Offline and the arm agree on this pair:** the offline checks could not separate replay and e999 either.
  - **Grape is replay's weakest task**, as the earliest task was for seq_ft, but far milder (6 or 4, against 0).
- **Not shown:**
  - **That e999 and replay are equal**, or which is better.
  - **How far LoRA is below replay on carrot and grape.** LoRA ran in sun and replay did not. On sausage the light does
    not explain it: LoRA placed 4 of 10 on the same scenes without sun, later the same day.
  - **Replay's best form.** The buffer is the first 20 % of the demos, not a chosen or random sample, and it leaves out
    `new_grape_2`. Half of each batch is old data, so it saw half the new-task samples of the other methods.
  - **More than one seed** per method, or fresh scenes.

## 10. Next

- All four methods of the forward three-task design have now run on the arm with their final and after-carrot models.
- **LoRA's light:** checked on sausage only (`runs/2026-12-16_piper_lora_arm.md` §3). Carrot without sun would be the next
  block. Lab access ends Mon 21 Dec.
- The Wasabi backup has not been run since this session.

## 11. Files

```
results/piper_rollouts/2026-12-16/
  1521…–1533…_rollout/       # stage2.pt, sausage (10)
  1535…–1552…_rollout/       # stage2.pt, carrot (10)
  1555…–1615…_rollout/       # stage2.pt, grape (12; 155902 and 160851 are the first runs of 23 and 73, not counted)
  1620…–1632…_rollout/       # stage1.pt, grape (10)
  1635…–1644…_rollout/       # stage1.pt, carrot (10)
  diag/                      # the scripts are LoRA's and 14 Dec's; scene_diff.txt and light_sessions.txt cover both models
    replay/  fail_0.jpg … fail_3.jpg, rim_check.jpg
      sausage/    sausage_events.json, grasp_targets.txt, scenes_*.jpg, outcomes_*.jpg
      carrot/     carrot_events.json, all_closes.txt, replay_carrot_*.jpg
      grape/      grape_events.json, all_closes.txt, replay_grape_*.jpg
      grape_s1/   grape_s1_events.json, all_closes.txt, replay_grape_s1_*.jpg
      carrot_s1/  carrot_s1_events.json, all_closes.txt, replay_carrot_s1_*.jpg
results/piper_serve/piper_grape_carrot__replay_p20__seed0__stage1{,__task_new_grape_plus_trim2_ho10_336}/
results/piper_serve/piper_grape_carrot_sausage__replay_p20__seed0__stage2{,__task_carrot_pot_trim2_ho10_336,__task_new_grape_plus_trim2_ho10_336}/
```
