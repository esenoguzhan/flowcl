# Piper on the arm (Thu 10 Dec): pot_stove alone placed 9 of 10 on its held-out scenes (8 of the original ten), the forward GPM model 7; after learning pot_stove, the forward model kept carrot (9 of 10) and grape (9) but lost sausage (0 of 10, against 8 before pot_stove): in sausage's scene it does pot_stove's task and carries the pan to the lid

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). The first arm session of pot_stove
(`pot_stove_trim2_ho10_336`, registered in `8699f27`; offline record `runs/2026-12-10_piper_potstove_offline.md`) and
of a four-task continual model. The user ran the arm. Claude checked every run afterwards from its logs and frames,
not only from the annotations. The reverse model did not run today; it is planned for Fri 11 Dec.
- **Zero-shot:** replan 8 and blending off in every run (`execute_k` 8, `blend_s` 0). No robot-side action changes.
  PiperStudio's limits are as in its config: first jump 0.15 rad, J5 0.35, J6 0.5; 60 s per run.
- **Code:** flowcl on `piper-table2`.
  - Alone's runs (12:27–12:56) were served by the code of `2b1c9b2`. Every later run was served by `d674a7c` (13:04),
    which added the arm-scene list (§2).
  - PiperStudio was `0fbe50b`, clean (`dirty: false` in all 55 runs).
  - Alone and forward on pot_stove were served from the Policy tab. Forward on sausage, carrot and grape was served
    by hand with `scripts/hw/serve_piper.py --task …` in tmux, one server at a time. PiperStudio was reconnected at
    each switch.
- **Logs:** `results/piper_rollouts/2026-12-10/` (55 runs, copied from `~/piper_rollouts/2026-12-10`). Checks are in
  `diag/` (§10).
  - Request logs from the Policy tab: `results/piper_serve/piper_potstove__shift8__single__piper__pot_stove_trim2_ho10_336__seed0__final/`
    and `results/piper_serve/piper_cl__piper_grape_carrot_sausage_potstove__gpm_projected_adam_e999__seed0__stage3/`.
  - Request logs from the hand-started servers:
    `results/piper_serve/piper_grape_carrot_sausage_potstove__gpm_projected_adam_e999__seed0__stage3__task_{sausage_pan_lid,carrot_pot,new_grape_plus}_trim2_ho10_336/`.
    Their console logs (`…stage3__{sausage,carrot,grape}.console.log`) are beside them.

## 1. The models (offline, 8–10 Dec)

From `runs/2026-12-10_piper_potstove_offline.md`. Joint MAE is measured on each task's 10 held-out demos, over the
executed ticks.

| | Checkpoint | Held-out joint MAE (rad) | What offline pointed at |
|---|---|---|---|
| Pot_stove alone | `results/piper_potstove/shift8/single__piper__pot_stove_trim2_ho10_336__seed0/checkpoints/final.pt` (`3e84dffa7b38bf97…`) | pot_stove 0.0304 | worst on 49, 71, 104 |
| Forward GPM e999, stage 3 (grape → carrot → sausage → pot_stove) | `results/piper_cl/piper_grape_carrot_sausage_potstove__gpm_projected_adam_e999__seed0/checkpoints/stage3.pt` (`d1084b602049093d…`) | pot_stove 0.0273; before → after pot_stove: sausage 0.0243 → 0.0303, carrot 0.0275 → 0.0294, grape 0.0303 → 0.0322 | see the list below |
| Reverse GPM e999 (pot_stove → sausage → carrot → grape), not run today | `results/piper_cl/piper_potstove_sausage_carrot_grape__gpm_projected_adam_e999__seed0/checkpoints/stage3.pt` (`bddd38c22928736b…`) | pot_stove 0.0324 | its opening falls a chunk late on 9 of 10 scenes |

What offline pointed at for the forward model:
- sausage was worse on all 10 scenes, and its gripper error rose from 5.1 to 8.1 mm;
- releases came earlier on carrot and grape;
- grape's carry-time openings rose from 0.11 to 0.44.

The references for the earlier tasks are:
- the 7 Dec session (`runs/2026-12-07_piper_e999_rollouts.md`): e999 `stage2.pt`, the forward model before pot_stove,
  and sausage alone;
- the 2 Dec session (`runs/2026-12-02_piper_carrot_rollouts.md`): carrot alone and the grape → carrot GPM model;
- the F1 gate on 30 Nov (`runs/2026-11-30_piper_f1_gate.md`): the F1 grape model (shift8).

## 2. The session, as set before the runs

- **Initial conditions:** each task's 10 held-out episodes, set up from the recorded first frame on the Policy tab:
  - pot_stove 5, 16, 27, 38, 49, 60, 71, 82, 93, and **pot_stove_eval 0 in place of 104** (see the next bullet);
  - sausage 20, 21, 40, 65, 76, 78, 93, 102, 107, 115;
  - carrot 5, 16, 27, 38, 49, 60, 71, 82, 93, 104;
  - grape 3, 7, 16, 23, 28, 34, 64, 69, 70, 73.

  The earlier tasks use the scenes of 7 Dec, so they are not fresh: grape's ran on 30 Nov, 2 Dec and 7 Dec, carrot's
  on 2 and 7 Dec, and sausage's on 7 Dec.
- **Scene 104 and pot_stove_eval 0.**
  - **Why 104 is replaced:** it is the only held-out scene outside the training data's coverage. Its pot, at x 113 mm,
    is the closest to the base of all 120 demos, and no training pot lies within 50 mm of it (the nearest is 121 mm
    away). Every other held-out scene has at least 2 training examples within 50 mm of both its pot and its stove.
  - **What replaces it:** a new scene recorded at 12:49 inside that coverage, `~/piper_datasets/pot_stove_eval`
    episode 0. It has 2 training pots and 4 training stoves within 50 mm. It was never trained on, and it lies outside
    the registry's pinned folders. Its checks are in `results/piper_dataset_checks/pot_stove_eval_2026-12-10/`.
  - **How:** the swap is in `configs/piper_arm_scenes.json`, read by `arm_scenes()` in `flowcl/deploy/piper_server.py`
    (`d674a7c`, 6 tests). Only the served held-out list changes. The replacement and its reason are in the server's
    metadata (`held_out_replaced`) and in each run's meta. The training split is untouched.
  - **When:** the replacement was made after alone's first session, which placed 8 of the original ten (§3).
- **Order (blocked):**

  | Model | Task | Time |
  |---|---|---|
  | Alone | pot_stove | 12:27–12:41 |
  | Alone | pot_stove_eval #0 | 12:53–12:56 |
  | Forward | pot_stove | 13:08–14:08 (a rerun of #0 at 15:04) |
  | Forward | sausage | 15:10–15:36 |
  | Forward | carrot | 15:46–16:05 |
  | Forward | grape | 16:13–16:28 |

- **Counting:** one run per model per scene. The first run on each scene counts, unless the scene was set up wrong;
  then the next run counts. Repeats are reported, not counted. What counts as success:
  - **Pot_stove:** the pot stands on the stove when the arm stops. The form's fields are sausage's; its "success"
    field is the outcome.
  - **Sausage:** both steps, the sausage in the pan and the lid covering the pan, as on 7 Dec.
  - **Carrot:** the carrot is in the pot. **Grape:** the grape is on the plate. Both as on 7 Dec.
- **Light:** daytime, 12:27–16:28. Every annotated run says "no sun" (§7).
- **No count was predicted.**

## 3. Pot_stove

The measures are those of §4 of the 7 Dec record (`pick_place_events.py`):
- grasp = the close;
- held = the width 1–2 s after it;
- release = the first tick after grasp + 1 s where the width exceeds held + 10 mm;
- arrive = the first tick after the grasp within 20 mm (x, y) of the release point;
- wait = release − arrive.

Demo values for the same scene are in brackets. Release z is in mm.

**Alone, 12:27–12:56**

| Run | Scene | Run time | Grasp (held) | Wait | Release z | Placed | Logs and frames |
|---|---|---|---|---|---|---|---|
| 122713 | 5 | 15.4 s | 5.4 s (6 mm) | 2.8 s (2.5) | 151 (153) | ✓ | |
| 122845 | 16 | 11.5 s | 4.2 s (9) | 1.2 s (1.8) | 149 (166) | ✓ | |
| 123028 | 27 | 14.7 s | 5.1 s (8) | 1.4 s (1.2) | 144 (145) | ✓ | |
| 123207 | 38 | 13.4 s | 5.0 s (7) | 1.2 s (2.2) | 148 (163) | ✓ | let go 72 mm (x, y) from the demo's point |
| 123315 | 49 | 13.3 s | 4.4 s (9) | 2.2 s (2.1) | 154 (155) | ✓ | |
| 123442 | 60 | 60.0 s (limit) | 6.4 s (8) | never | — | **✗** | held the pot over the stove, about 3 cm from the demo's release point, for 46 s; the command never opened |
| 123648 | 71 | 26.6 s | 4.8 s (9) | **13.7 s** (1.6) | 154 (153) | ✓ | |
| 123825 | 82 | 13.2 s | 5.1 s (7) | 2.0 s (1.2) | 150 (143) | ✓ | |
| 123926 | 93 | 13.2 s | 4.8 s (8) | 2.3 s (1.7) | 148 (159) | ✓ | |
| 124023 | 104 | 60.0 s (limit) | — | — | — | **✗** | never went down to the pot (lowest point 160 mm); closed on nothing at 23 s and opened again at 31 s, 148 mm from the demo's release point |
| 125337 | #0 | 17.5 s (stopped) | — | — | — | excluded | setup error, at the user's word: the pot was turned, handles at the sides, where the demo has one at the back (`eval0_handle_front.jpg`); the jaws came down around the whole pot |
| 125549 | #0 | 13.7 s | 4.8 s (8) | 2.0 s (2.4) | 148 (142) | ✓ | |

**Placed 8 of the original ten (60, 104 not), and 9 of 10 with #0 in place of 104.**

**Forward, 13:08–14:08**

| Run | Scene | Run time | Grasp (held) | Wait | Release z | Placed | Logs and frames |
|---|---|---|---|---|---|---|---|
| 130800 | 5 | 13.1 s | 5.3 s (6 mm) | 1.6 s (2.5) | 150 (153) | ✓ | |
| 130854 | 16 | 15.6 s | 7.6 s (8) | 2.5 s (1.8) | 146 (166) | ✓ | |
| 130944 | 27 | 18.3 s | 7.7 s (7) | — | 146 (145) | ✓ | a first close at 4.7 s (26 mm) reopened at 5.5 s; grasped at 7.7 s, released at 12.0 s |
| 134122 | 38 | 60.0 s (limit) | 5.1 s (9) | 1.7 s (2.2) | 144 (163) | **✗** | let go 5 mm (x, y) from the demo's point; the pot landed on the stove's rim and fell on its side beside the stove (frames 10.7–12.8 s); then closes on nothing over the stove to the limit |
| 134322 | 49 | 13.9 s | 5.5 s (7) | 2.3 s (2.1) | 154 (155) | ✓ | |
| 134807 | 60 | 12.6 s | 4.5 s (9) | 1.6 s (1.9) | 147 (158) | ✓ | |
| 135156 | 71 | 60.0 s (limit) | 4.9 s (5) | 2.5 s (1.6) | 158 (153) | **✗** | let go 41 mm from the demo's point; the pot tipped off the stove's side (frames 10.7–12.8 s); then closes on nothing, about once a second from 30 s |
| 135544 | 82 | 13.2 s | 5.1 s (7) | 2.0 s (1.2) | 154 (143) | ✓ | |
| 140707 | 93 | 13.8 s | 5.2 s (8) | 1.8 s (1.7) | 153 (159) | ✓ | |
| 140758 | #0 | 60.0 s (limit) | 5.3 s (**28**) | — | 168 (142) | **✗** | see below |
| 150408 | #0, rerun | 12.4 s | 5.5 s (6) | — | 145 | ✗ | not counted (logged as a free scene). Its first frame again shows the handles at the sides. Let go at 8.0 s, 47 mm from the demo's point; the pot ended leaning on the stove's rim (`fwd_eval0_rerun.jpg`) |

On #0 (140758):
- The pot was set up turned, handles at the sides, as in alone's excluded 125337.
- The jaws came down around the whole pot and knocked it on its side.
- The arm carried it for 35 s and let go at 40.4 s. The pot lay beside the stove to the end (`fwd_eval0_story.jpg`).
- The form ticks "success". The run counts, as a failure, at the user's decision.

**Placed 7 of 10 (38, 71, #0 not).**

| | Alone | Forward |
|---|---|---|
| Original nine (5–93) | 8 (60 not) | 7 (38, 71 not) |
| Scene 104 | ✗ | — (replaced before its runs) |
| #0 | ✓ (second run; the first excluded, setup) | ✗ (first run, set up like alone's excluded one; the rerun failed too) |
| **Success, 10 scenes** | **9 / 10** (8 / 10 on the original ten) | **7 / 10** |
| Run time, clean placements | 11.5–15.4 s | 12.6–15.6 s |
| Held at the stove without releasing | 60 (46 s) | none |
| Let go, then the pot fell off the stove's rim | none | 38, 71 (and the #0 rerun) |

- **The discordant scenes among the nine are 38, 60 and 71.**
  - Alone placed 38 and 71 (71 after a 13.7 s wait). Forward placed 60, where alone held the pot.
  - Forward's failures come at the placement. Where it let go relative to the demo does not separate them: on 38
    forward let go 5 mm from the demo's point and the pot fell, while alone let go 72 mm from it and the pot stood.
  - The frames show the pot's base caught on the stove's rim.
- **Offline, forward had the lower error** (0.0273 against 0.0304), from its gains on alone's worst scenes 49, 71 and
  104. On the arm, 49 placed for both, 71 failed for forward, and forward did not run 104.

## 4. Sausage (forward, served with `--task sausage_pan_lid_trim2_ho10_336`), 15:10–15:36

`grasp_targets.py` classifies each close by where it happened, against the demo of the same scene:
- at the sausage (the demo's sausage grasp);
- at the pan (where the demo let the sausage go);
- at the lid (the demo's knob grasp).

It also records the width held. The sausage holds at 38–39 mm and the lid's knob at about 20 mm. The pan's rim holds at
3–5 mm, the width at which pot_stove's pot is held.

| Run | Scene | Run time | Sausage grasp | Into the pan | The pan picked up | Lid on | Logs and frames |
|---|---|---|---|---|---|---|---|
| 151042 | 20 | 60.0 s (limit) | never | ✗ | 18.2 s (lost after 1 s); 23.4 s by the rim, carried 153 mm toward the lid | ✗ | the sausage untouched; the form's note: "tried to take pot" |
| 151416 | 21 | 60.0 s (limit) | never | ✗ | — | ✗ | the sausage untouched; 9 closes 37–76 mm from the lid's knob, held 0–13 mm, nothing carried |
| 151622 | 40 | 60.0 s (limit) | 4.7 s (39 mm) | 7.7 s | 11.3 s, carried 99 mm, set down 17 mm from the lid's knob; again at 48 s, carried 418 mm, still held at the end | ✗ | |
| 151832 | 65 | 57.3 s | 5.1 s (39) | 10.3 s | 12.6 s by the rim, carried 413 mm to the lid | ✗ | went home; the pan with the sausage stands at the lid |
| 152037 | 65, repeat | 41.9 s | 5.3 s (39) | 11.2 s | 17.6 s, carried 370 mm onto the lid | ✗ | not counted; ticked "success" with the note "task was not successful as it moved the pot" |
| 152432 | 76 | 60.0 s (limit) | 5.0 s (39) | 8.7 s | 11.9 s by the rim, carried 379 mm, set down 33 mm from the lid's knob | ✗ | then 9 more closes around it |
| 152658 | 78 | 60.0 s (limit) | never | ✗ | — | ✗ | the sausage untouched; 12 closes at or near the lid's knob, most under 1 s; at 54 s it lifted the lid by the knob and still held it at the limit, 118 mm from the pan |
| 152903 | 93 | 60.0 s (limit) | 15.4 s (**60**, across it) | ✗ | — | ✗ | let go at 28.6 s, 121 mm from the pan, beside the lid; from 34 s, 49 closes about twice a second with the jaws stopped at 90 mm, around the whole lid |
| 153054 | 102 | 60.0 s (limit) | 18.5 s (39), third try | 21.6 s | 23.8 s by the rim, carried 206 mm to the lid (51 mm from its knob at the end), held to the end | ✗ | |
| 153313 | 107 | 44.5 s (J3) | 5.1 s (**23**) | ✗ | went for the pan (7 closes, 12–20 mm held, 0.4–2.4 s) | ✗ | let go at 8.1 s and the sausage fell beside the pan; PiperStudio stopped the run: J3 at −2.757 rad, outside −2.743…−0.075 |
| 153459 | 115 | 60.0 s (limit) | 5.2 s (39) | 10.3 s | 12.7 s by the rim, carried to the lid and held there to the end (47 s) | ✗ | |

**Sausage in the pan 5 of 10 (40, 65, 76, 102, 115), lid on the pan 0 of 10: success 0 of 10.**

- **In six runs the model picked up the pan by its rim and carried it** (`pan_to_lid.jpg`, `strips_a.jpg`,
  `strips_b.jpg`).
  - In five it carried the pan with the sausage in it (40, 65, 76, 102, 115); in one without (20).
  - It carried the pan toward the lid each time, and set it on or beside the lid in four (40, 65, 76, 115).
  - That is pot_stove's task, with the pan as the pot and the lid as the stove. The sausage scene's pan is a small
    two-handled steel pot, like pot_stove's (which is carrot's pot), and the lid is round and steel with a knob in the
    middle.
- **In three runs it never touched the sausage** (20, 21, 78). It went to the pan (20) or to the lid (21, 78).
- **No lid reached the pan.** In 78 the lid was in the gripper at the limit, 118 mm from the pan, with the sausage
  still on the table.
- **No sausage fell during a carry.** The two that missed the pan were let go beside it (107) or beside the lid (93).

| | Sausage alone, 7 Dec | e999 `stage2.pt` (before pot_stove), 7 Dec | **Forward `stage3.pt`, today** |
|---|---|---|---|
| Sausage in the pan | 10 | 10 | **5** |
| Lid on the pan | 9 | 8 | **0** |
| **Success** | 9 / 10 | 8 / 10 | **0 / 10** |

- **Offline, sausage was the task pot_stove moved most:**
  - its error rose 25 % (0.0243 → 0.0303) and was worse on all 10 scenes;
  - its fit to its own training demos fell close to holding the last command;
  - carry-time openings rose (premature releases 0.07 → 0.28).
- **What the offline checks did not show is the switch to the other task.**

## 5. Carrot (forward, served with `--task carrot_pot_trim2_ho10_336`), 15:46–16:05

| Run | Scene | Run time | Grasp (held) | Wait | Release z, widest | Placed | Logs and frames |
|---|---|---|---|---|---|---|---|
| 154628 | 5 | 42.9 s (stopped) | — | — | — | excluded | setup error, at the user's word: the wrong pot was set out (the first-frame blend shows a pot in the right place). The carrot was dropped once and regrasped, held over the pot ~13 s, and in the pot at ~38.7 s; stopped at 42.9 s, not annotated |
| 154846 | 5 | 60.0 s (limit) | 7.9 s (36 mm) | never | — | **✗** | at the pot by ~12 s, then held the carrot over it to the limit (48 s); the command never opened (`tl_154846.jpg`) |
| 155051 | 16 | 20.6 s | 5.5 s (39) | 0.9 s (1.9) | 166 (177), 100 | ✓ | |
| 155206 | 27 | 23.7 s | 6.3 s (40) | 2.0 s (1.2) | 164 (179), 99 | ✓ | held to the limit on 2 and 7 Dec |
| 155358 | 38 | 49.2 s | 5.2 s (40) | 2.1 s (2.1) | 166 (177), **78** | ✓ | see below |
| 155543 | 49 | 15.9 s | 5.0 s (39) | 1.7 s (1.4) | 171 (179), 100 | ✓ | |
| 155717 | 60 | 24.9 s | 5.2 s (39) | 1.6 s (2.3) | 161 (178), 100 | ✓ | |
| 155940 | 71 | 19.2 s | 5.5 s (40) | 1.5 s (1.9) | 173 (178), 99 | ✓ | |
| 160136 | 82 | 15.4 s | 5.9 s (40) | 1.8 s (1.8) | 162 (178), 99 | ✓ | |
| 160343 | 93 | 22.8 s | 10.7 s (39) | — | —, 99 | ✓ | the first two closes (6.1, 7.7 s) caught nothing; grasped at 10.7 s, released at 15.2 s |
| 160449 | 104 | 18.9 s | 5.2 s (40) | 1.3 s (1.7) | 167 (168), 98 | ✓ | |

On 38 (155358):
- The carrot was in the pot at 10 s.
- At 20 s and again at 42 s the model grabbed the pot's rim (3–8 mm held) and dragged and tilted the pot
  (`tl_155358.jpg`).
- The carrot stayed in. The user ticked it as placed, with the note "placed the carrot but moved the pot".

**Placed 9 of 10 (5 not).** On the eight clean releases the waits were 0.9–2.1 s, median 1.65. The demos of the same
scenes took 1.2–2.3 s (median 1.85), and e999 before pot_stove took 1.3–6.0 s on 7 Dec (median 2.9).

| | Carrot alone, 2 Dec | GPM `stage1.pt` (grape → carrot), 2 Dec | e999 `stage2.pt` (→ sausage), 7 Dec | **Forward `stage3.pt` (→ pot_stove), today** |
|---|---|---|---|---|
| Placed | 10 / 10 | 9 / 10 (27 held) | 9 / 10 (27 held) | **9 / 10 (5 held)** |
| Partial release (the carrot fell in) | 5, 60, 71 | 38, 49, 71 | 71 | 38 |

- **The releases came sooner than on 7 Dec,** as the offline pair check said: carrot's planned opening moved 1.66
  ticks earlier, and the share executed rose from 0.33 to 0.44. The exception is 5, held to the limit.
- **27, held by both GPM models before, placed.** 5 held instead.
- **Pot_stove's grasp on the pot appeared once (38),** after the carrot was already in.

## 6. Grape (forward, served with `--task new_grape_plus_trim2_ho10_336`), 16:13–16:28

| Run | Scene | Run time | Grasp (held) | Wait | Release z | Placed | Logs and frames |
|---|---|---|---|---|---|---|---|
| 161302 | 3 | 47.1 s | 5.0 s (52 mm) | — | 116 (109), the first let-go | ✓ | see below |
| 161645 | 7 | 43.1 s | 12.5 s (51) | — | 132 | ✓ | see below |
| 161811 | 16 | 18.1 s | 5.5 s (50) | 3.0 s (3.1) | 123 (112) | ✓ | not annotated; the frames show the grape on the plate |
| 161908 | 23 | 15.5 s | 5.2 s (51) | 1.1 s (2.1) | 127 (126) | ✓ | not annotated; on the plate in the frames |
| 161959 | 28 | 48.0 s | 6.6 s (51) | 2.9 s (2.5) | 117 (125) | ✓ | then 7 closes on nothing over the grape on the plate, 15–42 s, nudging it; it stayed on (`tl_161959.jpg`) |
| 162124 | 34 | 24.8 s | 5.2 s (51) | 3.1 s (3.3) | 115 (115) | ✓ | |
| 162231 | 64 | 15.3 s | 5.8 s (50) | 2.6 s (3.1) | 135 (112) | ✓ | not annotated; on the plate in the frames |
| 162330 | 69 | 24.3 s | 9.3 s (42) | — | 139 (112) | ✓ | the first close (5.8 s) caught nothing; placed at 14.3 s |
| 162434 | 70 | 60.0 s (limit) | 9.4 s (45) | never | — | **✗** | the first close (5.2 s) caught nothing and moved the grape ~90 mm; held it over the plate 10–60 s, the command never opened |
| 162720 | 73 | 17.9 s | 4.9 s (51) | 2.2 s (1.8) | 139 (116) | ✓ | |

On 3 (161302):
- The model let go on the plate at 11.3 s, then closed on the grape again at 12.4 s.
- It held the grape over the plate, up to 184 mm high, for 25 s (`tl_161302.jpg`).
- It let go again at 37.3 s.

On 7 (161645):
- The first close (5.4 s) caught the grape's edge (13 mm) and lost it. The second (8.2 s) caught nothing.
- The grape moved ~120 mm. The model grasped it at 12.5 s and placed it at 20.0 s.
- It then made closes on nothing by the plate until 31 s.

**Placed 9 of 10 (70 not).**

| | Shift8 (F1 grape model), 30 Nov | GPM `stage1.pt`, 2 Dec | e999 `stage2.pt`, 7 Dec | **Forward `stage3.pt`, today** |
|---|---|---|---|---|
| Placed | 9 / 10 (69 held) | 8 / 10 (23, 70 held) | 8 / 10 (69 pushed away, 70 held) | **9 / 10 (70 held)** |
| Wait, clean releases | — | 3.0–37.7 s | 3.5–9.8 s, median 4.6 | 1.1–3.1 s, median 2.75 (demos 1.8–3.3) |
| Release z | 106–119 | 124–152 | 119–132 | 115–139 |

- **70 held again,** as for the two GPM models before. 69, which shift8 and e999 failed, placed after one missed
  close.
- **No grape fell during a carry,** although offline grape's carry-time openings had risen (0.11 → 0.44).
- **The waits on clean releases were shorter than e999's on 7 Dec.**
- **Three of the placed runs took over 40 s** (3, 7, 28).

## 7. Checks

- **Model and task, every run:** each run's meta holds the served checkpoint's sha256, `task_override`, the
  instruction and the held-out list. All match the plan above.
  - Alone's runs carry the original held-out list. The two runs on #0 were picked from the dataset list
    (`held_out: false` in their meta).
  - Every forward run carries the list with the swap and `held_out_replaced`.
- **Scenes:** each run's first front frame was blended with its demo's frame 0 (`*scenes_*.jpg`). The objects are in
  place in all 55 runs, except:
  - alone's 125337 and forward's 140758 and 150408 on #0, where the pot is turned, handles at the sides
    (`eval0_handle_front.jpg`, `fwd_eval0_setup_check.jpg`, `fwd_eval0_rerun.jpg`);
  - carrot 154628, where the wrong pot was set out, by the user's account.
- **Outcomes against the forms:**
  - **Pot_stove 140758:** ticked "success", but the frames show the pot beside the stove from 41 s to the end. It
    counts as a failure, by the user's decision.
  - **Sausage:** "in pot" is unticked on all ten, though the frames show the sausage in the pan in five. The success
    field is not affected. 152037 (65, repeat) is ticked "success" with a note that it was not.
  - **Carrot 154628:** stopped and not annotated; excluded (§5).
  - **Grape 16, 23 and 64:** not annotated. The frames show the grape on the plate, so they count as placed. 162434's
    form was saved after 162720's; both match the frames.
- **Light:** `light_check.py`, the 7 Dec measures. The whole visible table in each run's first frame is measured
  against every demo's frame 0. Runs on #0, and the free-scene rerun, are read against pot_stove's demos.

  | | demos: grey / sharp edges / ramp residual | today's runs |
  |---|---|---|
  | pot_stove (120 demos, 23 runs) | 146.9–156.8 / 0.002–0.028 / 0.049–0.073 | 153.5–160.9 / 0.002–0.029 / 0.057–0.075 |
  | sausage (126, 11) | 146.9–156.5 / 0.003–0.023 / 0.051–0.072 | 153.4–160.5 / 0.004–0.020 / 0.061–0.075 |
  | carrot (114, 11) | 147.7–157.0 / 0.003–0.015 / 0.052–0.072 | 152.1–160.7 / 0.004–0.017 / 0.060–0.070 |
  | grape (90, 10) | 148.3–157.1 / 0.000–0.001 / 0.045–0.052 | 154.6–156.8 / 0.000–0.000 / 0.060–0.062 |

  - **Brightness:** 15 of 55 runs are brighter than their task's brightest demo, by up to 4.1 grey levels
    (pot_stove 10 of 23, sausage 4 of 11, carrot 1 of 11).
  - **Sharp edges:** at most 0.002 above the demos' largest share, so there are no sun stripes.
  - **Ramp:** all 10 grape runs lie above the grape demos' ramp residual, by up to 0.010. The grape demos were
    recorded on 23 Nov. The runs lie within the ranges of the three tasks recorded on the same table, 30 Nov – 8 Dec.
  - **Brightness does not follow the outcomes:** the brightest pot_stove runs include placements (alone on 71,
    forward on 60) and a failure (forward on 71).
- **Execution:**
  - No inference failed. Nine requests still in flight when a run ended were discarded.
  - Latency p50 was 58.8–62.3 ms. The max was 111–123 ms in 7 runs, each the first after a server start or after the
    12:49 recording (125337), and ≤ 79.3 ms in the other 48.
  - The limiter acted on 3.5–24.7 % of ticks.
  - Ends: back at the start pose 37, the 60 s limit 15, stopped from the Policy tab 2 (125337, 154628), and
    PiperStudio's joint envelope 1 (153313).

## 8. What it shows, and what not

- **Shown:**
  - **Pot_stove:** on its held-out scenes, first try, alone placed 9 of 10 and forward 7 of 10. On the nine original
    scenes both ran, they placed 8 and 7.
  - **Carrot and grape:** the forward model, after pot_stove, places carrot (9) and grape (9) as the model before
    pot_stove did (9, 8), and as the single-task models (10, 9).
  - **Sausage:** the forward model lost it on the arm, 0 of 10 against 8 before pot_stove.
    - In six of ten sausage scenes it picked up the pan by its rim and carried it toward the lid. That is pot_stove's
      task with the pan as the pot and the lid as the stove. Five of the six came after sausage's first step was done.
    - Offline, sausage's error rose 25 %, but no offline check showed the model switching tasks.
  - **The same pot grasp appeared once in carrot (38),** after the carrot was in.
- **The failures at the target recur:**
  - holds without releasing: alone on pot_stove 60; forward on carrot 5 and grape 70; and grape 3, held 25 s before
    letting go;
  - new on pot_stove, a pot let go onto the stove's rim: forward 38, 71 and the #0 rerun.
- **Not shown:**
  - why the forward model does pot_stove in sausage's scene: whether it ignores the instruction, or the scene's look
    decides. The same-scene instruction test has still not run;
  - that GPM caused it, rather than any training on pot_stove after sausage: there is no seq_ft contrast, and one seed;
  - a difference between alone and forward on pot_stove: two or three discordant scenes. #0 is also treated unequally:
    alone's turned-pot run was excluded and rerun, forward's counted (its rerun failed too);
  - the reverse model, not run yet;
  - more than one run per scene. The order is blocked, so any drift over the afternoon falls on the later tasks;
  - fresh scenes for the earlier tasks: grape's ran in their fourth session, carrot's in their third, sausage's in
    their second.

## 9. Next

- **The reverse model on pot_stove's 10 scenes, Fri 11 Dec.**
  - It is served by hand and already up: tmux `rev_potstove`, `stage3.pt` (`bddd38c2…`), served with
    `--task pot_stove_trim2_ho10_336` and the swap in its list.
  - If time allows: the reverse model on carrot (the offline release deferral), then on the other earlier tasks.
- The same-scene instruction test (all objects in view, one start pose). It would show whether the instruction still
  steers the forward model in sausage's scene.
- The Wasabi backup, after the sessions.
- Still open from 6 Dec: e99 and e995 on the arm.

## 10. Files

```
results/piper_rollouts/2026-12-10/
  1227…–1240…_rollout/        # alone, pot_stove (10)
  125337, 125549_rollout/     # alone, pot_stove_eval #0 (125337 excluded: setup)
  1308…–1407…_rollout/        # forward, pot_stove (9)
  140758_rollout/             # forward, #0 (counted); 150408_rollout/ its rerun (free scene, not counted)
  1510…–1534…_rollout/        # forward, sausage (11; 152037 repeats 65)
  1546…–1604…_rollout/        # forward, carrot (11; 154628 excluded: wrong pot)
  1613…–1627…_rollout/        # forward, grape (10)
  diag/
    pick_place_events.py, pick_place_sheets.py      # one-object events and sheets (runs filtered by served task and dataset)
    timeline_sheet.py, light_check.py, light.json
    pot_events.json, pot_demo_events.json, pot_scenes_*.jpg, pot_outcomes_*.jpg     # alone on pot_stove
    eval0_events.json, eval0_*.jpg                                                  # alone on #0, the handle checks
    fwd_pot_events.json, fwd_pot_*.jpg, fwd_tl_38.jpg, fwd_tl_71.jpg               # forward on pot_stove
    fwd_eval0_events.json, eval0_story.py, fwd_eval0_*.jpg                          # forward on #0, and its rerun
    sausage_fwd/   sausage_events.py (served-task filter), sausage_sheets.py, sausage_fwd_events.json,
                   grasp_targets.py, grasp_targets.txt, strips.py, strips_a.jpg, strips_b.jpg, pan_to_lid.jpg,
                   scenes_*.jpg, outcomes_*.jpg
    carrot_fwd/    carrot_fwd_events.json, all_closes.py, all_closes.txt, fwd_carrot_*.jpg, tl_154628.jpg,
                   tl_154846.jpg, tl_155358.jpg
    grape_fwd/     grape_fwd_events.json, all_closes.py, all_closes.txt, fwd_grape_*.jpg, tl_161302.jpg, tl_161959.jpg
results/piper_dataset_checks/pot_stove_eval_2026-12-10/    # #0's data checks
configs/piper_arm_scenes.json                              # the swap of 104 for #0 (d674a7c)
```
