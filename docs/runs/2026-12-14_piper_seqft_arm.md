# Piper on the arm (Mon 14 Dec): seq_ft after grape → carrot → sausage placed 13 of 30 on the three tasks' held-out scenes (sausage 8, carrot 5, grape 0) against GPM e999's 25 (8, 9, 8) on 7 Dec; it lost the grasp on the two earlier tasks, not the release

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). The arm session of the unprotected control
for the forward three-task design. The user ran the arm. Claude checked every run afterwards from its logs and frames,
not only from the forms, at the user's request.
- **Zero-shot:** replan 8 and blending off in every run (`execute_k` 8, `blend_s` 0). No robot-side action changes.
  PiperStudio's limits are as in its config; 60 s per run.
- **Code:** flowcl `52b5c8d` on `piper-table2` when the servers started (serving code last changed in `d674a7c`).
  PiperStudio `0fbe50b`, clean (`dirty: false` in all 31 runs).
- **Serving:** by hand with `scripts/hw/serve_piper.py`, one server at a time in tmux (`seqft_sausage`,
  `seqft_carrot`, `seqft_grape`). Sausage, the checkpoint's own last task, was served with the defaults; carrot and
  grape with `--task`. PiperStudio was reconnected through `POST /api/policy/connect` after each switch and showed the
  new task each time.
- **Logs:** `results/piper_rollouts/2026-12-14/` (31 runs, copied from `~/piper_rollouts/2026-12-14`). Checks are in
  `diag/` (§7, §10). Request logs:
  `results/piper_serve/piper_grape_carrot_sausage__seq_ft__seed0__stage2{,__task_carrot_pot_trim2_ho10_336,__task_new_grape_plus_trim2_ho10_336}/`.

## 1. The model (offline, 11–13 Dec)

- **Run:** `results/piper_cl/piper_grape_carrot_sausage__seq_ft__seed0`, queue `scripts/queue_piper_baselines.sh`
  (`8f5aa55`, `52b5c8d`), window `gpu_window_1211_2109`, "QUEUE DONE ok" Sun 13 Dec 11:00.
- **Path:** GPM e999's exactly, without the protection.
  - **Stage 0, grape:** the F1 grape model (`results/piper_weekend/plus45_shift8/…/final.pt`, `8d57cfa5…`), adopted
    untrained. Its normalisation stats are frozen for the later tasks.
  - **Stage 1, carrot:** 36,200 steps (`piper_grape_carrot__seq_ft__seed0`).
  - **Stage 2, sausage:** 72,400 steps, by resume of stage 1. `stage2.pt` sha256 `29c598fd1c610bbb…`.
  - Seed namespace `piper_grape_carrot__seq_ft__seed0`, e999's: the same batches, flow times and noise.
  - It is a whole-method control. seq_ft trains all 53.95M parameters; GPM projects 41.95M registry weights. So
    freezing and projection both differ.
- **Held-out offline error** (joint MAE over the executed 8 ticks, rad / gripper mm; each task's 10 held-out demos):

  | Task | Single-task model | e999 `stage2.pt` | **seq_ft `stage2.pt`** | Holding the state |
  |---|---|---|---|---|
  | grape | 0.0278 / 5.3 | 0.0303 / 7.1 | **0.0405 / 12.3** | 0.048 |
  | carrot | 0.0293 / 6.0 | 0.0275 / 5.8 | **0.0360 / 6.6** | 0.054 |
  | sausage | 0.0254 / 4.9 | 0.0243 / 5.1 | **0.0244 / 4.7** | 0.048 |

  On training demos seq_ft's grape and carrot error equals its held-out error (0.040, 0.036), so it no longer fits
  either task's own demos. e999's training error stays at 0.018 and 0.013.
- **Relight check, clean frames** (`relight_check_<task>.json`; seq_ft against e999):
  - grape: openings on time 0.1 against 0.4; a plausible reach 0.3 against 0.6 (reach cosine 0.34 against 0.54);
    releases early 0.8 against 0.1;
  - carrot: releases on time 0.1 against 0.9; a plausible reach 0.7 against 0.8;
  - sausage: level (releases on time 1.0 for both).
- **Release pair check, after sausage** (`release_check/pair.json`): on grape's demos the share of executed releases
  fell from 0.74 to 0.30 across sausage's stage (e999: 0.72 to 0.70).
- **Predicted before the session** (Claude, in the chat, from the release checks): seq_ft would keep sausage, hold the
  carrot over the pot and release the grape early. Sausage held. The carrot and grape failures came at the grasp
  instead (§4, §5).

## 2. The session, as set before the runs

- **Initial conditions:** each task's 10 held-out episodes, set from the recorded first frame on the Policy tab. They
  are 7 Dec's and 11 Dec's scenes, so the comparison with e999 is scene by scene. None is fresh:
  - sausage 20, 21, 40, 65, 76, 78, 93, 102, 107, 115;
  - carrot 5, 16, 27, 38, 49, 60, 71, 82, 93, 104;
  - grape 3, 7, 16, 23, 28, 34, 64, 69, 70, 73.
- **Order (blocked):** sausage 13:56–14:10, carrot 14:16–14:34, grape 14:38–14:56.
- **Counting:** as on 7 and 11 Dec. One run per scene, and the first run on each scene counts.
  - **Sausage:** both steps, the sausage in the pan and the lid on the pan. **Carrot:** the carrot is in the pot.
    **Grape:** the grape is on the plate. An object still held when the run ends does not count (7 Dec's grape 70,
    11 Dec's sausage 21).
  - The forms carry sausage's fields for every task ("in pot", "lid on pot"); "success" is the second tick.
  - Where the frames and a form disagree, the frames decide (§7), with one exception.
  - **The exception, the user's decision:** carrot 104 is counted as a failure ("Count 104 as failed", after the
    check). By the frames the carrot is in the pot at the end; the form ticks "in pot" but not success.
- **Light:** "no sun" on every form, and the frames agree (§7).

## 3. Sausage (the checkpoint's own task, served with the defaults), 13:56–14:10

What each close landed on (`sausage/grasp_targets.py`): the sausage held at 37–39 mm, the lid's knob at about 20 mm,
an empty close at 0.

| Run | Scene | Run time | Sausage grasp (held) | Into the pan | Lid grasp | Lid on | What happened |
|---|---|---|---|---|---|---|---|
| 135620 | 20 | 60.0 s (limit) | 11.6 s (38), let go after 0.4 s, never lifted | ✗ | — | ✗ | then hovered open over the sausage, within 2 mm, from 16 s to the limit |
| 135813 | 21 | 48.6 s | 6.2 s (39) | ✓ | 18.2 s | ✓ | held the lid 25 s before letting go |
| 140012 | 40 | 24.0 s | 5.2 s (39) | ✓ | 15.9 s | ✓ | |
| 140122 | 65 | 38.3 s | 6.5 s (39) | ✓ | 21.4 s | ✓ | let the lid go 113 mm from the pan at 28 s, gripped the knob again at 30.3 s and put it on |
| 140317 | 76 | 60.0 s (limit) | 5.3 s (39) | ✓ | 14.1 s | ✗ | carried the lid over the pan and held it there, (120, −141, 144) mm, from 20 s to the limit; the command never opened |
| 140505 | 78 | 36.0 s | 5.5 s (39) | ✓ | 18.2 s | ✓ | six short closes on the knob over the pan, 26–32 s |
| 140625 | 93 | 32.1 s | 13.0 s (39), after an empty close at 9.6 s | ✓ | 22.6 s | ✓ | |
| 140740 | 102 | 25.0 s | 5.1 s (39) | ✓ | 17.2 s | ✓ | |
| 140849 | 107 | 23.9 s | 5.2 s (39) | ✓ | 14.2 s | ✓ | |
| 140950 | 115 | 26.2 s | 6.8 s (39) | ✓ | 17.8 s | ✓ | |

**Success 8 of 10** (forms and frames agree). The sausage reached the pan in 9 of 10. Successes took 24–49 s.

| Scene | Sausage alone, 7 Dec | e999, 7 Dec | **seq_ft, today** |
|---|---|---|---|
| 20 | ✓ | ✓ | ✗ let go unlifted, hovered |
| 40 | ✓ | ✗ knob gripped at 12 mm | ✓ |
| 76 | ✗ lid held over the pan | ✗ lid tilted | ✗ lid held over the pan |
| the other 7 | ✓ | ✓ | ✓ |
| **Success** | **9 / 10** | **8 / 10** | **8 / 10** |

- **76 failed the same way as the sausage-alone model on 7 Dec:** the lid held over the pan to the limit, at nearly
  the same point ((121, −133, 155) mm then).

## 4. Carrot (served with `--task carrot_pot_trim2_ho10_336`), 14:16–14:34

Measures as on 7 and 11 Dec (`pick_place_events.py`, `carrot/all_closes.py`). Demo values for the same scene are in
`carrot/carrot_events.txt`.

| Run | Scene | Run time | Grasp (held) | Release: z, widest | Placed | What happened |
|---|---|---|---|---|---|---|
| 141620 | 5 | 60.0 s (limit) | 5.0 s (**0**) | — | ✗ | a jaw pushed the carrot aside on the way down (3.7–4.3 s); it left both views by 4.8 s; the gripper closed on nothing and stayed shut to the limit |
| 141755 | 16 | 60.0 s (limit) | three closes at **8 mm**, 5.1–9.4 s | — | ✗ | the jaw tips closed on the carrot's side, 16–30 mm from the demo's grasp point; then shut beside it to the limit |
| 141948 | 27 | 42.6 s (stopped from the tab) | three closes at **7–9 mm**, 5.5–9.4 s | — | ✗ | as 16, then moved toward the pot with nothing; not annotated |
| 142059 | 27, rerun | 23.1 s | 5.8 s (**0**) | — | ✗ | not counted; closed on nothing 12 mm from the demo's grasp point, home at 23 s |
| 142307 | 38 | 60.0 s (limit) | ten closes at **7–17 mm**, 41–60 s | — | ✗ | hovered open 42–51 mm from the demo's grasp point for 41 s, then short closes there |
| 142504 | 49 | 60.0 s (limit) | 6.6 s (40) | 154 mm, 99 | ✓ | then shut and held still near (488, 25, 160) mm from about 20 s to the limit ("didn't return home") |
| 142646 | 60 | 21.6 s | 5.5 s (39) | 141, 74 | ✓ | |
| 142859 | 71 | 20.2 s | 6.1 s (38) | 144, 76 | ✓ | |
| 143005 | 82 | 21.2 s | 6.7 s (40) | 141, 96 | ✓ | |
| 143118 | 93 | 23.1 s | 5.7 s (39) | 143, 75 | ✓ | **not annotated**; the carrot is in the pot in the frames |
| 143235 | 104 | 60.0 s (limit) | 6.1 s (40) | 155, 76 | **✗** (the user's decision) | the carrot in the pot from 11.8 s to the end in the frames, while the arm hovered open over the pot to the limit (width 75 mm against a 95 mm command); the form ticks "in pot" but not success |

**Placed 5 of 10 as counted** (49, 60, 71, 82, 93). The carrot ended in the pot in 6 of 10; 104 is counted as a failure
by the user's decision (§2). The forms give 4 (93 not annotated).
- **Four failures came at the grasp** (5, 16, 27, 38). Every carrot that was carried was released into the pot (6 of 6).
- **Releases came lower than the demos':** at 141–155 mm, against the demos' 168–179 mm and e999's 162–178 mm on
  7 Dec.

| | Carrot alone, 2 Dec | e999, 7 Dec | **seq_ft, today** |
|---|---|---|---|
| Placed | 10 / 10 | 9 / 10 (27 held over the pot) | **5 / 10** (5, 16, 27, 38 never grasped it; 104 hovered over the pot to the limit) |

## 5. Grape (served with `--task new_grape_plus_trim2_ho10_336`), 14:38–14:56

| Run | Scene | Run time | First close (held) | Grasped | On the plate at the end | What happened |
|---|---|---|---|---|---|---|
| 143842 | 3 | 60.0 s (limit) | 5.4 s (**0**), 15 mm from the demo's grasp point | ✗ | ✗ | the grape ahead of the jaws at the close; then ten short closes by the plate (0–14 mm) |
| 144029 | 7 | 60.0 s (limit) | 5.7 s (45) | ✓ | ✗ | **put the grape on the plate at 14.2 s**, picked it up again at 16.4 s (44 mm) and held it at the plate to the limit; the form ticks "in pot", not success |
| 144232 | 16 | 60.0 s (limit) | 14.7 s (**0**), 21 mm away | ✗ | ✗ | shut to the limit |
| 144418 | 23 | 60.0 s (limit) | 4.6 s (**0**), 2 mm away | ✗ | ✗ | the grape ahead of the jaws; pushed away; 16 short closes on nothing near the plate |
| 144604 | 28 | 60.0 s (limit) | 5.7 s (**0**), 72 mm from the grape, **24 mm from the plate** | ✗ | ✗ | went for the plate, which sits next to the grape in this scene; 13 more closes |
| 144744 | 34 | 60.0 s (limit) | 28.8 s (**0**), 29 mm away; grasped at 38.4 s (44) | ✓ | ✗ | **put the grape on the plate at 45.2 s**, gripped it again at 49.5 s, lifted it 32 mm and let go at 52.6 s; at the limit it sat on the plate's rim, half over the edge; the form ticks "in pot", not success |
| 144923 | 64 | 60.0 s (limit) | 5.0 s (10), 24 mm away | ✗ | ✗ | 11 closes, none on the grape; shut to the limit |
| 145136 | 69 | 60.0 s (limit) | 6.2 s (2), 26 mm away | ✗ | ✗ | the grape ahead of the jaws; it stayed near where it started; shut 49 s |
| 145314 | 70 | 60.0 s (limit) | 5.8 s (0), 23 mm away | ✗ | ✗ | the grape ahead of the jaws; five more closes on nothing |
| 145526 | 73 | 60.0 s (limit) | 4.5 s (11), 18 mm away | ✗ | ✗ | the grape ahead of the jaws, then pushed away |

**Placed 0 of 10** (forms and frames agree).
- **Every run reached the 60 s limit.** The first close came at the usual time (4.5–6.2 s in 8 of 10; demos 4.5–9.3 s)
  but short of or beside the grape. In the wrist frames around the first close, the grape sits ahead of the jaws in 3, 23, 69, 70 and 73.
- **The grape was grasped twice, and set on the plate both times** (7, 34). Neither run left it there: 7 took it back
  up and held it, and 34 ended with it on the rim.

| | F1 grape model (shift8), 30 Nov | e999, 7 Dec | **seq_ft, today** |
|---|---|---|---|
| Placed | 9 / 10 (69 held) | 8 / 10 (69 knocked away, 70 held) | **0 / 10** |

## 6. The three tasks together

| Task | Its place in the run | **seq_ft, today** | e999, 7 Dec | Exact tests (seq_ft against e999) |
|---|---|---|---|---|
| sausage | 3rd (last) | **8 / 10** | 8 / 10 | discordant 20 (e999 only), 40 (seq_ft only) |
| carrot | 2nd | **5 / 10** | 9 / 10 | Fisher p = 0.14; McNemar on 4 discordant scenes (5, 16, 38, 104, all e999's), p = 0.13 |
| grape | 1st | **0 / 10** | 8 / 10 | Fisher p = 0.0007; McNemar on 8 discordant scenes, all e999's, p = 0.008 |
| **Total** | | **13 / 30** | **25 / 30** | Fisher p = 0.003 |

With carrot 104 counted by its end state (the carrot in the pot), the total would be 14 / 30 (p = 0.006).

## 7. Checks

- **Model and task, every run:** each run's meta holds the served checkpoint's sha256 (`29c598fd1c61…` in all 31),
  the `task_override` (none for sausage; carrot's and grape's for the others) and the held-out list. All 31 runs were
  held-out scenes.
- **Scenes** (`diag/scene_diff.py`, `scene_diff.txt`; sheets `*scenes_*.jpg`): each run's first front frame against
  its demo's frame 0. Mean grey difference 3.4–8.6; the objects are in place in all 31 (by eye on the sheets).
- **Light:**
  - No sun: 11 Dec's sun runs differed from their demos by 15.6–19.1 grey levels; today's by 3.4–8.6.
  - **`light_check.py`:** grape's runs were brighter than the brightest grape demo in 6 of 10 (by 0.2–2.4 grey
    levels; 143842 and 145526 by 2.3–2.4). Carrot 142859 and 143005 were brighter by 0.5 and 0.1, and 142504's ramp
    residual fell 0.001 below the demos' range. Everything else stays inside the demos' ranges. On 11 Dec a grape run
    0.7 brighter than the demos placed.
- **Outcomes against the forms:** all 31 checked against the event logs and the frames.
  - **Sausage:** all 10 agree.
  - **Carrot:**
    - 27's first run is not annotated (stopped from the tab, no grasp): a failure.
    - 93 is not annotated: the carrot is in the pot.
    - 104 ticks "in pot" but not success: the frames show the carrot in the pot to the end (§4). Counted as a failure,
      the user's decision (§2).
    - 49 ticks success with "didn't return home": the carrot is in the pot.
  - **Grape:** 7 and 34 tick "in pot" but not success. The frames agree that neither ended with the grape free on
    the plate (§5).
- **Execution:**
  - No inference failed. Ten requests still in flight when a run ended were discarded.
  - Latency p50 was 59.4–61.4 ms. The max was 109.5–115.2 ms in the first run after each server start (135620,
    141620, 143842), and ≤ 84.6 ms in the other 28.
  - The limiter acted on 3.3–12.0 % of ticks.
  - Ends: the 60 s limit 17, back at the start pose 13, stopped from the Policy tab 1 (141948).

## 8. What it shows, and what not

- **Shown:**
  - **On the same 30 scenes, seq_ft placed 13 and e999 25** (Fisher p = 0.003). The difference is on the two earlier
    tasks: grape 0 against 8 (p = 0.0007) and carrot 5 against 9 (p = 0.14). On sausage, the last task, they are level at 8.
  - **Success falls with how early the task was learned:** sausage (last) 8, carrot 5, grape (first) 0. The rev3
    model on 11 Dec showed the same gradient (4, 9, 10 from first to last). GPM e999 flattened it on 7 Dec (8, 9, 8).
  - **seq_ft lost the earlier tasks' grasps, not their releases.** On carrot and grape, 12 of the 15 failed runs never
    grasped the object. Of the other three, grape 7 and 34 set the grape on the plate and then gripped it again, and
    carrot 104 put the carrot in the pot and hovered over it to the limit. Every carried carrot was released into the
    pot, and both carried grapes were set on the plate.
  - **The offline release checks pointed at the wrong step.** They flagged carrot's release (on time 0.1) and grape's
    (early 0.8). On the arm, releases worked when there was something to release. The reach measure did point the
    right way on grape: plausible reach 0.3 against e999's 0.6.
  - **On sausage seq_ft behaves like the sausage-alone model:** level success, and the same 76 failure.
- **Not shown:**
  - **That projection alone made the difference.** seq_ft trains all 53.95M parameters; GPM projects 41.95M and
    freezes the rest (§1). An `allowlist_ft` run would separate the two.
  - **More than one seed.** One seed per method, 10 scenes per task.
  - **Fresh scenes:** every scene had run on the arm before.
  - **The same day and light as e999's runs:** e999 ran on 7 Dec, also without sun. The order within each session is
    blocked, so any drift falls on the later tasks; here grape ran last.

## 9. Next

- **LoRA over the three tasks** (grape → carrot → sausage as one chain, like e999 and seq_ft): the queue step is
  committed (`266586c`: `lora_b` resumes `piper_grape_carrot__lora__seed0`'s `stage1.pt` onto sausage, ~14 h plus
  ~0.5 h of checks) and not launched. The user will plan it. The two per-task LoRA runs from the weekend stay on disk
  and are not on the arm.
- The Wasabi backup, after the session.

## 10. Files

```
results/piper_rollouts/2026-12-14/
  1356…–1409…_rollout/       # sausage (10)
  1416…–1432…_rollout/       # carrot (11; 141948 is 27's first run, stopped; 142059 its rerun, not counted)
  1438…–1455…_rollout/       # grape (10)
  diag/                      # 11 Dec's scripts, pointed at this day
    pick_place_events.py, pick_place_sheets.py, timeline_sheet.py, light_check.py, light.json, light_check.txt,
    scene_diff.py, scene_diff.txt
    sausage/  sausage_events.py, sausage_events.json, sausage_events.txt, grasp_targets.py, grasp_targets.txt,
              sausage_sheets.py, scenes_*.jpg, outcomes_*.jpg
    carrot/   carrot_events.json, carrot_events.txt, all_closes.py, all_closes.txt, seqft_carrot_*.jpg,
              tl_141620_5.jpg, tl_141620_5b.jpg, tl_143235_104.jpg
    grape/    grape_events.json, grape_events.txt, all_closes.py, all_closes.txt, seqft_grape_*.jpg,
              tl_144029_7.jpg, tl_144744_34.jpg, ends_7_34.jpg, end_34.jpg
results/piper_cl/piper_grape_carrot_sausage__seq_ft__seed0/   # the run and its checks (§1)
results/piper_queue/baselines/queue_20261211_210953/          # the queue's logs
```
