# Piper on the arm (Wed 16 Dec): LoRA after grape → carrot → sausage placed 15 of 30 on the three tasks' held-out scenes in sun (sausage 5, carrot 4, grape 6) and 9 of 30 when all three blocks were repeated without sun (4, 2, 3), against GPM e999's 25 (8, 9, 8) and seq_ft's 13 (8, 5, 0). Its model after carrot placed 5 of 10 grapes and 8 of 10 carrots

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). The arm session of the LoRA baseline for the
forward three-task design: its final model on all three tasks, then its model after carrot (`stage1.pt`) on grape and
carrot (§7), as for seq_ft on 14 Dec (`runs/2026-12-14_piper_seqft_arm.md`). The user ran the arm. Claude checked every
run afterwards from its logs and frames, not only from the forms, at the user's request.
- **The light differs from the sessions it is compared with.** Sun fell on the table in all 52 runs; e999's session
  (7 Dec) and seq_ft's (14 Dec) had none.
  - **All three final-model blocks were repeated without sun the same day, 17:04–18:00: 9 of 30** (sausage 4, carrot 2,
    grape 3; §3–§6). So the sun did not lower LoRA's score, and the gap to e999 is not the light.
  - **The reported score stays the first blocks' 15 of 30,** the user's decision for sausage and fixed for carrot and
    grape before they were repeated. It is the kinder of the two to LoRA.
- **Zero-shot:** replan 8 and blending off in every run (`execute_k` 8, `blend_s` 0). No robot-side action changes.
  PiperStudio's limits are as in its config; 60 s per run.
- **Code:** flowcl `04f8629` on `piper-table2`. PiperStudio `0fbe50b`, clean (`dirty: false` in all 52 runs).
- **Serving:** sausage from PiperStudio's Policy tab; the other four blocks by hand with `scripts/hw/serve_piper.py` in
  tmux (`lora_carrot`, `lora_grape`, `lora_s1_grape`, `lora_s1_carrot`), one server at a time. Each checkpoint's own last
  task was served with the defaults (sausage on `stage2.pt`, carrot on `stage1.pt`), the earlier tasks with `--task`.
- **Logs:** `results/piper_rollouts/2026-12-16/` (68 runs, copied from `~/piper_rollouts/2026-12-16`): the 52 of this
  session, and 16 of the sausage-alone model that the user filmed before it (§8). Checks are in `diag/` (§11).

## 1. The model

- **Run:** `results/piper_cl/piper_grape_carrot_sausage__lora__seed0`, `stage2.pt` sha256 `0c2b8eda8cf53e3b…`. Training
  and offline checks: `runs/2026-12-16_piper_lora_replay_offline.md`.
- **Path:** e999's and seq_ft's. Grape is the F1 grape model, adopted untrained; then rank-16 adapters on carrot (36,200
  steps) and on sausage (72,400), merged into the weights after each task.
- **Held-out offline error after sausage** (joint MAE, rad; LoRA / e999 / seq_ft): grape 0.0388 / 0.0303 / 0.0405, carrot
  0.0418 / 0.0275 / 0.0360, sausage 0.0264 / 0.0243 / 0.0244.
- **Predicted before the session** (Claude, from the offline checks): sausage level with the others (about 8); carrot at
  most 5, failing at the release; grape at most 3. How it came out is in §6.

## 2. The session, as set before the runs

- **Initial conditions:** each task's 10 held-out episodes, set from the recorded first frame on the Policy tab. They
  are e999's and seq_ft's scenes, so the comparison is scene by scene. None is fresh:
  - sausage 20, 21, 40, 65, 76, 78, 93, 102, 107, 115;
  - carrot 5, 16, 27, 38, 49, 60, 71, 82, 93, 104;
  - grape 3, 7, 16, 23, 28, 34, 64, 69, 70, 73.
- **Order (blocked):** `stage2.pt`: sausage 13:28–13:45, carrot 13:49–14:04, grape 14:07–14:22. Then `stage1.pt`:
  grape 14:24–14:38, carrot 14:40–14:53.
- **Counting:** as on 7, 11 and 14 Dec. One run per scene, and the first run on each scene counts. Sausage needs both
  steps; the carrot must be in the pot and the grape on the plate. An object still held when the run ends does not
  count. The forms carry sausage's fields for every task; "success" is the second tick.
  - **One exception, the user's decision:** `stage1.pt` on grape 73 is counted by its second run ("use 2nd run for
    73"). The first ended on a safety stop at 3.8 s, before the gripper opened.
  - `stage1.pt` on carrot 60 was also run twice, after a safety stop at 9.2 s. Both runs failed.
- **The scores are the first blocks'** (the user's decision on sausage: "I will use the first one"), as the first-run rule
  has it. The repeats without sun are reported apart.
- **A safety stop** ends a run when the policy asks for something outside PiperStudio's limits: a joint angle more than
  0.15 rad beyond the range of the task's training actions, or a first target too far from where the arm is. A run that
  had already placed its object when it was stopped counts as placed, as the user marked it (grape 69 and 73, and 28 on
  `stage1.pt`).

## 3. Sausage (the checkpoint's own task, served with the defaults), 13:28–13:45

What each close landed on (`sausage/grasp_targets.py`): the sausage held at 39 mm, the lid's knob at about 20 mm, an
empty close at 0.

| Run | Scene | Run time | Sausage grasp (held) | Into the pan | Lid grasp | Lid on | What happened |
|---|---|---|---|---|---|---|---|
| 132855 | 20 | 40.0 s | 9.8 s (39 mm) | ✓ | 25.6 s | ✓ | |
| 133028 | 21 | 24.0 s | 5.4 s (39) | ✓ | never | ✗ | went to the lid with the gripper shut, stayed above it 15–19 s, never opened, and went home |
| 133144 | 40 | 37.1 s | 5.4 s (39) | ✓ | 19.1 s | ✓ | |
| 133403 | 65 | 60.0 s (limit) | never | ✗ | 14.8 s | ✗ | **went to the lid first**, carried it to the sausage and put it down there; then seven closes by the sausage, none of which held it |
| 133608 | 76 | 29.3 s | 4.6 s (39) | ✓ | 19.3 s | ✓ | one empty close beside the knob first |
| 133728 | 78 | 50.9 s (**safety stop**, J6) | never | ✗ | never | ✗ | stayed beside the sausage with the gripper shut until about 14 s, moved to the lid, and closed twice on nothing |
| 133923 | 93 | 27.9 s | 8.3 s (39) | ✓ | 19.5 s | ✓ | |
| 134035 | 102 | 60.0 s (limit) | never: closes at 6.6 and 8.1 s let it slip out | ✗ | — | ✗ | shut from 8 s to the limit |
| 134232 | 107 | 60.0 s (limit) | 11.1 s (39) | ✓ | never | ✗ | six closes at the lid from 26.6 s, none holding the knob (0–13 mm) |
| 134444 | 115 | 30.0 s | 7.8 s (39) | ✓ | 19.7 s | ✓ | |

**Success 5 of 10** (forms and frames agree). The sausage reached the pan in 7 of 10. Successes took 28–40 s.

| Scene | Sausage alone, 7 Dec | e999, 7 Dec | seq_ft, 14 Dec | **LoRA, today** |
|---|---|---|---|---|
| 20 | ✓ | ✓ | ✗ | ✓ |
| 21 | ✓ | ✓ | ✓ | ✗ lid skipped |
| 40 | ✓ | ✗ | ✓ | ✓ |
| 65 | ✓ | ✓ | ✓ | ✗ lid first |
| 76 | ✗ | ✗ | ✗ | **✓** |
| 78 | ✓ | ✓ | ✓ | ✗ neither grasped |
| 102 | ✓ | ✓ | ✓ | ✗ sausage slipped out |
| 107 | ✓ | ✓ | ✓ | ✗ knob never held |
| 93, 115 | ✓ | ✓ | ✓ | ✓ |
| **Success** | **9 / 10** | **8 / 10** | **8 / 10** | **5 / 10** |

- **The failures are spread over both steps and their order:** three runs never carried the sausage (65, 78, 102), and
  two put it in the pan but never gripped the lid (21, 107).

**The same ten scenes without sun, 17:04–17:19 (reported apart, not counted)**

The same checkpoint and settings, one run per scene, in the order 21, 65, 78, 102, 107, 115, 20, 40, 76, 93. The first
frames differ from the demos' by 4.6–6.3 grey levels, against 15.9–17.8 in the sun block. Checks are in
`diag/sausage_nosun/`.

| Run | Scene | Run time | Sausage grasp (held) | Into the pan | Lid grasp | Lid on | In sun | What happened |
|---|---|---|---|---|---|---|---|---|
| 171438 | 20 | 60.0 s (limit) | 6.3 s (22 mm) | never let go | — | ✗ | ✓ | held the sausage by the pan to the limit; the form ticks "in pan" |
| 170446 | 21 | 26.1 s | 6.0 s (39) | ✓ | 17.7 s | **✓** | ✗ | |
| 171613 | 40 | 28.1 s | 5.2 s (39) | ✓ | slipped at 15.0 s (12 mm) | ✗ | ✓ | one more empty close at the lid, then home |
| 170552 | 65 | 25.6 s | 5.8 s (38) | ✓ | 15.6 s | **✓** | ✗ | |
| 171717 | 76 | 60.0 s (limit) | 4.0 s (39) | ✓ | 35.6 s | ✗ | ✓ | three empty closes at the lid first; then held it beside the pan to the limit |
| 170812 | 78 | 60.0 s (limit) | never | ✗ | never | ✗ | ✗ | the gripper never opened; hovered between the sausage and the lid |
| 171911 | 93 | 30.0 s (**safety stop**, J3) | five closes, 0–13 mm | ✗ | — | ✗ | ✓ | pushed the sausage away |
| 171028 | 102 | 22.4 s | 5.0 s (39) | ✓ | 14.2 s | **✓** | ✗ | |
| 171137 | 107 | 60.0 s (limit) | 5.1 s (39) | ✓ | never | ✗ | ✗ | five closes at the lid, none holding the knob |
| 171322 | 115 | 31.2 s | 6.0 s (39) | ✓ | 18.2 s | **✓** | ✓ | |

**Success 4 of 10** (the forms agree on success in all ten).
- **The sun is not what held LoRA back on sausage.** Both blocks are well below e999's and seq_ft's 8 of 10.
- **Seven of the ten scenes changed between the two blocks:** 21, 65 and 102 were won, 20, 40, 76 and 93 lost. Only 115
  placed twice, and 78 and 107 failed twice. So single scenes say little for this model; the block totals are steadier.
- **Both blocks together: 9 of 20,** against 8 of 10 for e999 (Fisher p = 0.12).

## 4. Carrot (served with `--task carrot_pot_trim2_ho10_336`), 13:49–14:04

Measures as on 14 Dec (`pick_place_events.py`, `carrot/all_closes.py`).

| Run | Scene | Run time | Grasp (held) | Release: time, z, widest | Placed | What happened |
|---|---|---|---|---|---|---|
| 134913 | 5 | 20.6 s | 4.8 s (**0**) | — | ✗ | a jaw pushed the carrot away on the way down; it was out of both views by 4.8 s; home with nothing |
| 135041 | 16 | 27.1 s | 4.7 s (40 mm) | 17.7 s, 146 mm, 58 | ✓ | |
| 135143 | 27 | 39.3 s | 5.2 s (39) | 29.7 s, 150, 74 | ✓ | held it at the pot for 21 s first |
| 135257 | 38 | 31.6 s (**safety stop**, J1 jump) | three closes, 17.9–29.0 s, none held | — | ✗ | knocked the carrot toward the pot with the gripper shut, then closed on nothing beside it |
| 135500 | 49 | 26.8 s | 6.1 s (40) | 11.6 s, 136, 71 | ✓ | the pot was shifted afterwards, with the carrot in it |
| 135624 | 60 | 60.0 s (limit) | 5.6 s (**0**) | — | ✗ | open around the carrot, 9 mm from the demo's grasp point, but closed on nothing; shut to the limit |
| 135824 | 71 | 60.0 s (limit) | five closes, 0–6 mm | — | ✗ | all beside the carrot |
| 140010 | 82 | 20.4 s | 10.7 s (40) | 14.3 s, 152, 76 | ✓ | |
| 140133 | 93 | 53.6 s (**safety stop**, J1) | 14 closes, 0–11 mm | — | ✗ | short closes around the carrot |
| 140307 | 104 | 60.0 s | three closes, 0 mm | — | ✗ | shut beside the carrot, pushing it, until it left the view; reached home at the limit |

**Placed 4 of 10** (16, 27, 49, 82; forms and frames agree).
- **All six failures came at the grasp.** Every carrot it picked up went into the pot (4 of 4). seq_ft failed the same
  way on 14 Dec: four of its five failures were at the grasp.
- **Releases came lower than the demos'**, at 136–152 mm against 174–179, as seq_ft's did (141–155).

| | Carrot alone, 2 Dec | e999, 7 Dec | seq_ft, 14 Dec | **LoRA, today** |
|---|---|---|---|---|
| Placed | 10 / 10 | 9 / 10 (27 held over the pot) | 5 / 10 | **4 / 10** |

**The same ten scenes without sun, 17:34–17:46 (reported apart, not counted)**

Checks are in `diag/carrot_nosun/`.

| Run | Scene | Run time | Grasp (held) | Placed | In sun | What happened |
|---|---|---|---|---|---|---|
| 173457 | 5 | 0.1 s (**safety stop**, J4 jump) | — | ✗ | ✗ | stopped on its first chunk; not annotated |
| 173501 | 5, rerun | 17.4 s | three closes, 0–10 mm | ✗ | ✗ | home with nothing; not annotated, the pot is empty in the frames |
| 173624 | 16 | 60.0 s (limit) | 6.8 s (36 mm) | ✗ | ✓ | **picked it up and dropped it beside the pot** at 10.3 s; five more closes on nothing |
| 173759 | 27 | 21.5 s | 6.3 s (40) | **✓** | ✓ | let go at 9.6 s, z 152 |
| 173854 | 38 | 11.3 s (**safety stop**, J3) | never opened | ✗ | ✗ | pushed the carrot with the gripper shut |
| 173936 | 49 | 8.1 s (**safety stop**, J3) | never opened | ✗ | ✓ | the same |
| 174023 | 60 | 30.6 s (**safety stop**, J3) | two closes, 0 mm | ✗ | ✗ | the first was 1 mm from the demo's grasp point |
| 174133 | 71 | 60.0 s (limit) | four closes, 0–11 mm | ✗ | ✗ | |
| 174321 | 82 | 21.0 s | 9.5 s (40) | **✓** | ✓ | let go at 15.5 s, z 132 |
| 174413 | 93 | 26.8 s (**safety stop**, J3) | two closes, 0–8 mm | ✗ | ✗ | |
| 174520 | 104 | 28.5 s (**safety stop**, J1) | seven closes, 0–10 mm | ✗ | ✗ | |

**Placed 2 of 10** (27, 82), whichever run of 5 is counted. Both had also placed in sun.
- **Seven of the eight failures are at the grasp again;** 16 lost the carrot at the pot.
- **Six of the 11 runs ended on a safety stop.**

## 5. Grape (served with `--task new_grape_plus_trim2_ho10_336`), 14:07–14:22

| Run | Scene | Run time | Grasp (held) | On the plate at the end | What happened |
|---|---|---|---|---|---|
| 140759 | 3 | 60.0 s (limit) | 4.7 s (62 mm, across it) | ✗ | **the grape slipped out on the way**, at 6.5 s, and landed beside the plate; shut to the limit |
| 141003 | 7 | 25.2 s | 4.9 s (50) | ✓ | let go at 10.5 s; gripped it twice more on the plate before leaving |
| 141101 | 16 | 46.8 s | 10.3 s (50) | ✓ | let go at the plate's edge at 15.2 s and pushed it off; picked it up again at 33.8 s and put it on the plate |
| 141221 | 23 | 35.6 s | three closes, 0 mm | ✗ | pushed the grape away to the edge of the table; home with nothing |
| 141404 | 28 | 25.7 s | 4.7 s (51) | ✓ | |
| 141526 | 34 | 41.5 s | 30.2 s (60), after four empty closes | ✓ | |
| 141646 | 64 | 42.4 s (**safety stop**, J1) | 5.1 s (60), again at 22.9 s (64) | ✗ | **put the grape on the plate at 27 s, then gripped the plate's rim at 37.4 s and tipped the grape off** |
| 141807 | 69 | 29.5 s (**safety stop**, J6) | 6.1 s (43) | ✓ | let go at 11.3 s; stopped before getting home |
| 142000 | 70 | 39.2 s (**safety stop**, J3) | five closes, 0 mm | ✗ | pushed the grape across the table |
| 142120 | 73 | 44.0 s (**safety stop**, J6) | 27.4 s (51) | ✓ | let go at 31.2 s; stopped before getting home |

**Placed 6 of 10** (7, 16, 28, 34, 69, 73; forms and frames agree). On 28 and 73 the grape lies partly over the rim.
- **It grasped the grape in 8 of 10 runs**, against 2 of 10 for seq_ft after the same three tasks.
- **On 64 the form ticks "in pot" but not success.** The frames agree with the failure: the grape was on the plate from
  27 s until the arm tipped the plate.

| | F1 grape model (shift8), 30 Nov | e999, 7 Dec | seq_ft, 14 Dec | **LoRA, today** |
|---|---|---|---|---|
| Placed | 9 / 10 | 8 / 10 | 0 / 10 | **6 / 10** |

**The same ten scenes without sun, 17:47–18:00 (reported apart, not counted)**

Checks are in `diag/grape_nosun/`.

| Run | Scene | Run time | Grasp (held) | On the plate at the end | In sun | What happened |
|---|---|---|---|---|---|---|
| 174738 | 3 | 37.3 s | 8.1 s (49 mm), after one empty close | **✓** | ✗ | put it down at the rim, gripped it again at 12.8 s and let go on the plate at 16.3 s |
| 174846 | 7 | 60.0 s (limit) | four closes, 0–8 mm | ✗ | ✓ | |
| 175023 | 16 | 56.3 s (**safety stop**, J3) | seven closes, 0–10 mm | ✗ | ✓ | pushed the grape along the table |
| 175155 | 23 | 60.0 s (limit) | five closes, 0–10 mm | ✗ | ✗ | pushed the grape to the table's edge |
| 175342 | 28 | 32.4 s | 4.3 s (51) | **✓** | ✓ | let go at 9.3 s |
| 175443 | 34 | 60.0 s (limit) | five closes, 0–9 mm | ✗ | ✓ | pushed the grape over the plate to the table's corner |
| 175624 | 64 | 23.6 s (**safety stop**, J6) | five closes, 1–17 mm | ✗ | ✗ | |
| 175730 | 69 | 49.6 s | seven closes, 0–11 mm | ✗ | ✓ | home with nothing |
| 175844 | 70 | 37.3 s | 4.2 s (50) | **✓** | ✗ | let go at 8.7 s |
| 175949 | 73 | 60.0 s (limit) | four closes, 0–12 mm | ✗ | ✓ | |

**Placed 3 of 10** (3, 28, 70; forms and frames agree).
- **It grasped the grape in 3 of 10 runs,** against 8 in sun. Every grape it carried ended on the plate.

## 6. The three tasks together

| Task | Its place in the run | **LoRA, today** | e999, 7 Dec | seq_ft, 14 Dec | LoRA against e999 | LoRA against seq_ft |
|---|---|---|---|---|---|---|
| sausage | 3rd (last) | **5 / 10** | 8 / 10 | 8 / 10 | Fisher p = 0.35 | p = 0.35 |
| carrot | 2nd | **4 / 10** | 9 / 10 | 5 / 10 | p = 0.06 | p = 1.00 |
| grape | 1st | **6 / 10** | 8 / 10 | 0 / 10 | p = 0.63 | p = 0.011 |
| **Total** | | **15 / 30** | **25 / 30** | **13 / 30** | p = 0.013 | p = 0.80 |

- **Scene by scene against e999:** 14 scenes placed only by e999, 4 only by LoRA (sausage 40 and 76, carrot 27, grape
  69); exact McNemar p = 0.03. Against seq_ft: 10 only by LoRA, 8 only by seq_ft, p = 0.81.
- **Without sun LoRA placed 9 of 30** (sausage 4, carrot 2, grape 3), in the light of e999's and seq_ft's sessions:

  | Against | Total | Fisher | Scenes only LoRA placed / only the other, McNemar |
  |---|---|---|---|
  | LoRA in sun | 15 | p = 0.19 | 5 / 11, p = 0.21 |
  | GPM e999 | 25 | p = 0.0001 | 2 / 18, p = 0.0004 |
  | Replay, today | 23 | p = 0.0006 | 3 / 17, p = 0.003 |
  | seq_ft | 13 | p = 0.42 | 4 / 8, p = 0.39 |

  - **16 of the 30 scenes changed between the two lights.** Four placed twice (sausage 115, carrot 27 and 82, grape 28) and
    ten failed twice.
  - **LoRA's lead over seq_ft on grape shrinks to 3 against 0** (p = 0.21).
  - **Predicted before the repeats** (Claude, in the chat): carrot 3–6, came out 2; grape 4–7, came out 3.
- **The predictions (§1) were wrong on two of three counts, and on the failing step.** Sausage came out at 5, not 8;
  grape at 6, not at most 3. Carrot's count held (4), but it failed at the grasp, not at the release.

## 7. The model after carrot (`stage1.pt`), 14:24–14:53

`results/piper_cl/piper_grape_carrot__lora__seed0/checkpoints/stage1.pt` (`59804c105332d2f6…`): grape adopted, then
carrot; sausage not yet learned.

**Grape (served with `--task new_grape_plus_trim2_ho10_336`), 14:24–14:38**

| Run | Scene | Run time | Grasp (held) | Release: time, z | Placed | What happened |
|---|---|---|---|---|---|---|
| 142428 | 3 | 60.0 s (limit) | 4.5 s (53 mm) | **never** | ✗ | held over the plate, z 139 mm, to the limit |
| 142609 | 7 | 60.0 s (limit) | 4.7 s (51) | **never** | ✗ | held over the plate, z 131 |
| 142755 | 16 | 14.3 s | 5.3 s (50) | 9.2 s, 125 | ✓ | |
| 142842 | 23 | 24.4 s | 5.3 s (52) | 19.6 s, 136 | ✓ | waited 12 s at the plate |
| 142938 | 28 | 30.6 s (**safety stop**, J6) | 6.2 s (51) | 13.8 s, 140 | ✓ | stopped before getting home |
| 143053 | 34 | 60.0 s (limit) | 6.6 s (49) | opened at 59.5 s, closed on it again | ✗ | held over the plate, z 131 |
| 143232 | 64 | 60.0 s (limit) | 5.3 s (51) | **never** | ✗ | held over the plate, z 148; the command opened to 37 mm at most, narrower than the grape |
| 143413 | 69 | 60.0 s (limit) | three closes, 0–11 mm | — | ✗ | pushed the grape along the table |
| 143559 | 70 | 54.3 s | 4.6 s (50) | 44.4 s, 141 | ✓ | waited 38 s at the plate |
| 143731 | 73 | 3.8 s (**safety stop**, J6) | — | — | ✗ | stopped before opening; **not counted** (the user's decision) |
| 143744 | 73, rerun | 16.6 s | 5.5 s (51) | 12.7 s, 122 | ✓ | **counted** |

**Placed 5 of 10 as counted; 4 of 10 by first runs** (forms and frames agree). It picked the grape up in 9 of the 10
counted runs. On four of those it held the grape over the plate to the limit, which is how GPM (2 scenes) and seq_ft
(5) also failed after carrot.

**Carrot (its own task, served with the defaults), 14:40–14:53**

| Run | Scene | Run time | Grasp (held) | Release: time, z | Placed | What happened |
|---|---|---|---|---|---|---|
| 144043 | 5 | 12.4 s | 5.6 s (40 mm) | 9.6 s, 191 | ✓ | |
| 144252 | 16 | 13.3 s | 5.4 s (40) | 8.9 s, 171 | ✓ | |
| 144359 | 27 | 29.3 s | 13.9 s (40) | 21.9 s, 167 | ✓ | |
| 144508 | 38 | 60.0 s (limit) | three closes, 0 mm | — | ✗ | pushed the carrot to the pot before the first close, at 14.5 s, which was 67 mm from where the demo grasped it |
| 144702 | 49 | 14.2 s | 4.2 s (40) | 8.2 s, 161 | ✓ | |
| 144807 | 60 | 9.2 s (**safety stop**, J3) | — | — | ✗ | the gripper opened 8 mm at most; stopped with it shut over the carrot |
| 144839 | 60, rerun | 60.0 s (limit) | — | — | ✗ | the gripper never opened (3 mm at most) in 60 s |
| 145019 | 71 | 15.8 s | 6.4 s (40) | 12.3 s, 180 | ✓ | |
| 145111 | 82 | 21.1 s | 8.4 s (40) | 15.3 s, 158 | ✓ | |
| 145213 | 93 | 15.9 s | 7.3 s (41) | 12.1 s, 175 | ✓ | |
| 145308 | 104 | 15.2 s | 4.8 s (40) | 9.6 s, 168 | ✓ | |

**Placed 8 of 10** (38 and 60 failed; forms and frames agree).

**After carrot and after sausage, on the same scenes**

| Task | GPM e99 after carrot, 2 Dec | seq_ft after carrot, 14 Dec | **LoRA after carrot** | **LoRA after sausage** | seq_ft after sausage | GPM e999 after sausage, 7 Dec |
|---|---|---|---|---|---|---|
| grape | 8 / 10 | 1 / 10 | **5 / 10** (4 by first runs) | **6 / 10** | 0 / 10 | 8 / 10 |
| carrot | 9 / 10 | 10 / 10 (9 by first runs) | **8 / 10** | **4 / 10** | 5 / 10 | 9 / 10 |

- **Carrot was learned, then lost across sausage's stage:** 8 → 4. All four scenes that changed were lost (5, 71, 93,
  104); McNemar p = 0.13.
- **Grape did not fall further across sausage's stage** (5 → 6), but the failure moved, as with seq_ft: after carrot it
  mostly did not let go (4 of 5 failures); after sausage three of four failures were lost in or before the carry (3, 23,
  70).

## 8. Light and safety stops

**Sun.** Every first frame shows sun streaks across the table (`diag/*/…scenes_*.jpg`); none of the forms notes it.
- Each run's first frame differs from its demo's by 12–18 grey levels on `stage2.pt` and by 8–18 on `stage1.pt`, falling
  through the afternoon (`scene_diff.txt`). On 14 Dec it was 2.8–8.6, and 15.6–19.1 in 11 Dec's sun runs.
- **On grape's table the streaks are far outside the demos:** ramp residual 0.071–0.081, against 0.045–0.052 in the
  demos and 0.044–0.050 in every earlier grape block compared here (`light_sessions.txt`). On carrot, sharp edges reach
  0.025 against the demos' 0.015. On sausage both measures stay inside the demos' range.
- **What the sun did to other models:**
  - **Sausage alone, today, 12:50–13:20, in stronger shadows** (ramp residual 0.076–0.119): 16 filmed runs on free
    scenes, not annotated. By the frames, the sausage went into the pan in 15 and the lid on in 9. Six of the seven
    failures were stopped by the user before the limit. The same model placed 9 of 10 held-out scenes on 7 Dec without
    sun. The scenes differ, so this is only a hint that sun makes the lid step harder.
  - **The reverse GPM model on 11 Dec** placed 7 of the 8 carrots it ran in sun, but only 1 of 6 sausage scenes rerun
    in sun (all six had already failed without it).
- **The sun did not lower LoRA's score:** the same 30 scenes without it gave 9, against 15 in it (§6). In those blocks
  the first frames differ from the demos' by 3.4–8.2 grey levels, and the front view's median colour matches e999's and
  seq_ft's sessions (154 / 150 / 150 against 155 / 152 / 150 and 154 / 151 / 150; 138 / 137 / 140 in sun).
- **Why it did worse without sun is not known.** The difference is within chance (p = 0.19). The repeats also ran last,
  after about five hours on the arm, and no other model was scored after 17:00 to rule out a drift.
  - **Filmed runs right after them speak against one, without being a control** (18:07–18:35, free scenes the user chose,
    no forms, some stopped from the tab; read from the last frames). On one-object tasks the other models worked: carrot
    alone placed 4 of 5, grape alone 4 of 5, and e999 3 of 3 carrots and 4 of 5 grapes. None of the 32 runs ended on a
    safety stop. On sausage, both steps were done in 5 of 8 runs by the sausage-alone model and in 2 of 6 by e999, whose
    sausage went into the pan every time.

**Safety stops.** 10 of the 52 runs ended on one: 7 of 30 on `stage2.pt` (sausage 78, carrot 38 and 93, grape 64, 69, 70
and 73) and 3 of 22 on `stage1.pt` (grape 28 and 73's first run, carrot 60's first run).
- **This is new.** seq_ft had none in 52 runs, and all sessions from 30 Nov to 14 Dec together had 6 in 253 (Fisher
  p < 0.001). Nine of today's ten are joint angles outside the training range, against two of those six.
- **It is LoRA, not the sun:** without sun 9 of its 31 runs ended on one (sausage 1, carrot 6, grape 2), eight of them on
  joint angles outside the training range. seq_ft and replay had none in 104 runs without sun, and the sausage-alone
  model none in its 16 in today's sun.
- Three came after the object was placed. The others ended runs that had not succeeded yet, so some could still have
  done so in the time left.

## 9. Checks

- **Model and task, every run:** each run's meta holds the served checkpoint's sha256 (`0c2b8eda8cf5…` in the 30
  `stage2.pt` runs, `59804c105332…` in the 22 `stage1.pt` runs) and its task. All 52 were held-out scenes.
- **Scenes:** the objects are in place in all 52 (by eye on the scene sheets).
- **Outcomes against the forms:** all 52 checked against the event logs and the frames. Every annotated result agrees.
  The two first runs that ended on an early safety stop (143731, 144807) are not annotated. The forms tick "in pot" but
  not success on grape 64, and on three of the four grapes `stage1.pt` held over the plate (7, 34, 64).
- **Execution:** no request failed; 8 still in flight when a run ended were discarded. Latency p50 was 59.0–61.8 ms; the
  max was 107–122 ms in the first run after each server start and ≤ 75.7 ms otherwise. The limiter acted on 4.5–28.6 % of
  ticks, against 2.7–15.7 % for seq_ft.
- **Ends:** back at the start pose 29, the 60 s limit 13, a safety stop 10.

## 10. What it shows, and what not

- **Shown:**
  - **On the same 30 scenes LoRA placed 15, e999 25 and seq_ft 13.** LoRA's shortfall against e999 is clear in the total
    (p = 0.013), and clearer in the same light (9 against 25, p = 0.0001). In total it is level with seq_ft.
  - **LoRA keeps a little of grape where seq_ft keeps none:** 6 in sun (p = 0.011), 3 without (p = 0.21). seq_ft kept the
    last task fully (8) where LoRA placed 5 and 4.
  - **LoRA does not show seq_ft's gradient** (8, 5, 0 from last task to first): it is at 5, 4, 6 in sun and 4, 2, 3
    without. It is weak on every task, the one it learned last included.
  - **On carrot, LoRA lost the grasp, not the release**, as seq_ft did.
  - **The offline checks misjudged this model again.** They flagged carrot's release, but nearly all carrot
    failures were at the grasp (13 of 14 over both lights), and they put grape near seq_ft's level, where the arm placed
    6 and 3 against 0.
- **Not shown:**
  - **How e999 or the other methods do in sun,** and how `stage1.pt` does without it: only LoRA's final model was repeated.
  - **That LoRA forgets less than seq_ft in general:** one seed per method, 10 scenes per task.
  - **Why LoRA leaves the training range so often.** The stops are counted here, not explained.
  - **LoRA's best setting on Piper.** Rank and learning rate come from LIBERO.
  - **Fresh scenes:** every scene had run on the arm before.

## 11. Next and files

- **Replay (`replay_p20`) ran later the same afternoon, without sun:** 23 of 30 (21 by first runs), no safety stops
  (`runs/2026-12-16_piper_replay_arm.md`).
- **LoRA's light check is complete** for its final model (§3–§6).
- The Wasabi backup has not been run since this session.

```
results/piper_rollouts/2026-12-16/
  1250…–1319…_rollout/       # sausage alone, free scenes, filmed (16; not part of the comparison)
  1328…–1344…_rollout/       # stage2.pt, sausage (10)
  1349…–1403…_rollout/       # stage2.pt, carrot (10)
  1407…–1421…_rollout/       # stage2.pt, grape (10)
  1424…–1437…_rollout/       # stage1.pt, grape (11; 143731 is 73's first run, 143744 its counted rerun)
  1440…–1453…_rollout/       # stage1.pt, carrot (11; 144807 is 60's first run, 144839 its rerun)
  1704…–1719…_rollout/       # stage2.pt, sausage again, without sun (10; reported apart)
  1734…–1745…_rollout/       # stage2.pt, carrot again, without sun (11; 173457 is 5's first run, 173501 its rerun)
  1747…–1759…_rollout/       # stage2.pt, grape again, without sun (10)
  1807…–1835…_rollout/       # filmed free scenes, not scored (32): the three single-task models, then e999 on each task
  diag/                      # 14 Dec's scripts, changed only to skip the free-scene runs; new: strips.py, light_sessions.py
    pick_place_events.py, pick_place_sheets.py, timeline_sheet.py, strips.py, light_check.py, light.json,
    light_check.txt, light_sessions.py, light_sessions.txt, scene_diff.py, scene_diff.txt, fail_s1.jpg
    sausage/   sausage_events.{py,json,txt}, grasp_targets.{py,txt}, sausage_sheets.py, scenes_*.jpg, outcomes_*.jpg,
               fail_0.jpg, fail_1.jpg, free_scene_videos.jpg, free_scene_ends.jpg
    sausage_nosun/  sausage_events.json, grasp_targets.txt, scenes_*.jpg, outcomes_*.jpg, fail_0.jpg, fail_1.jpg
    carrot_nosun/   carrot_events.{json,txt}, all_closes.txt, lora_carrot_nosun_*.jpg, fail_0.jpg
    grape_nosun/    grape_events.{json,txt}, all_closes.txt, lora_grape_nosun_*.jpg, fail_0.jpg, fail_1.jpg
    carrot/    carrot_events.json, all_closes.{py,txt}, lora_carrot_*.jpg, fail_0.jpg, fail_1.jpg
    grape/     grape_events.json, all_closes.{py,txt}, lora_grape_*.jpg, fail_0.jpg, fail_1.jpg, ends_check.jpg
    grape_s1/  grape_s1_events.{json,txt}, all_closes.txt, lora_s1_grape_*.jpg
    carrot_s1/ carrot_s1_events.{json,txt}, all_closes.txt, lora_s1_carrot_*.jpg
```
