# Piper on the arm (Mon 7 Dec): GPM e999 after sausage placed 25 of 30 on the three tasks' held-out scenes (sausage 8, carrot 9, grape 8), level with the model before sausage on carrot and grape; sausage alone placed 9 of 10 on the same sausage scenes

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). First arm session of the third Piper task
(`sausage_pan_lid_trim2_ho10_336`, registered in `7742e25`) and of a three-task continual model. The user ran the
arm; Claude checked every run from its logs and frames afterwards, not only from the annotations.
- **Zero-shot:** replan 8 and blending off in every run (`execute_k` 8, `blend_s` 0). No robot-side action changes.
  PiperStudio's limits as in its config (first jump 0.15 rad, J5 0.35, J6 0.5; 60 s per run).
- **Code:** flowcl `7d36009` on `piper-table2` (serving code last changed in `7742e25`); PiperStudio `0fbe50b`, clean
  (`dirty: false` in every run's meta). Served by hand with `scripts/hw/serve_piper.py` (defaults; `--task` for carrot
  and grape), one server at a time, PiperStudio reconnected and its tally reset at each switch.
- **Logs:** `results/piper_rollouts/2026-12-07/` (44 runs, copied from `~/piper_rollouts/2026-12-07`). Request logs in
  `results/piper_serve/piper_grape_carrot_sausage__gpm_projected_adam_e999__seed0__stage2{,__task_carrot_pot_trim2_ho10_336,__task_new_grape_plus_trim2_ho10_336}/`
  and `results/piper_serve/single__piper__sausage_pan_lid_trim2_ho10_336__seed0__final/`. Checks in `diag/` (§8).

## 1. Where the models come from (offline, 4–7 Dec)

No record was written for these runs; the numbers are in each run folder's `offline_check_<task>.json`,
`start_check_<task>.json` and `release_check/pair*.json`.

- **Sausage alone** (queue `queue_piper_sausage.sh`, done Fri 4 Dec 11:37):
  `results/piper_sausage/shift8/single__piper__sausage_pan_lid_trim2_ho10_336__seed0/checkpoints/final.pt`
  (`020c935e7d3cbde0…`), the shift8 recipe, 72,400 steps on the 109 clean demos.
- **GPM e99, grape → carrot → sausage** (same queue, done Fri 4 Dec 23:08): the grape → carrot GPM run
  (`runs/2026-12-01_piper_carrot_gpm.md`) resumed from `stage1.pt` onto sausage. The release pair check found carrot's
  release deferred after sausage (on carrot's held-out demos, never released 25 → 79 %), and the memory check
  (`piper_release_check.py memory --task carrot`, `bb328f5`) read it as a general leak, not a release-specific one.
  The user rejected replay of earlier tasks ("against the thesis").
- **Three replay-free variants** (window `gpu_window_1205_2342`, queue `queue_piper_variants.sh`, `7d36009`, all 33 steps
  rc = 0, done Mon 7 Dec 06:26), each resumed from the same `stage1.pt` and changing one thing from e99:
  **e999** (carrot's memory rebuilt at threshold 0.999 on resume), **e995** (0.995), **1x** (sausage at 36,200 steps).

| Model (`stage2.pt`) | Sausage joint / gripper | Departs home ≤ 6 s, sun | Grape joint / gripper | Carrot release vs e99, on carrot's held-out demos | Grape vs e99 |
|---|---|---|---|---|---|
| e99 | 0.0232 rad / 5.04 mm | 0.931 | 0.0298 / 7.74 | — (never released 79 %) | — |
| **e999** (`3da1c3e86bf97c31…`) | 0.0243 / 5.11 | 1.000 | 0.0303 / 7.07 | **+0.20 [+0.05, +0.38]** (never 35 %) | worse: demos −0.09, 30 Nov −0.13 |
| 1x | 0.0234 / 5.15 | 0.986 | 0.0298 / 7.53 | +0.02 [+0.00, +0.06] | worse on all three |
| e995 | 0.0232 / 5.05 | 0.917 | 0.0297 / 7.30 | −0.00 [−0.02, +0.02] (never 59 %, moved to late) | worse on 30 Nov (−0.10) |
| sausage alone | 0.0254 / 4.88 | 0.931 | — | — | — |

- **By the selection rule fixed on 5 Dec, no variant is eligible** (each fails the grape check; e995 also the sun
  departure), so e99 stays by the rule.
- **The user decided on 6 Dec that the arm, not the offline rule, picks among e99, e995 and e999** (1x dropped), and
  that all three arm results are to be reported as a sweep. Today, by the user's choice, **only e999 ran** ("which one
  is best? I wanna start with that"; e999 is the only variant with a clear carrot gain offline), then sausage alone as the
  sausage reference.

## 2. The session, as set before the runs

- **Initial conditions:** each task's 10 held-out episodes, set up from the recorded first frame on the Policy tab:
  - sausage 20, 21, 40, 65, 76, 78, 93, 102, 107, 115 (demos whose frames show the operator's hand past the mask;
    never trained on; held out by the user's choice on 3 Dec);
  - carrot 5, 16, 27, 38, 49, 60, 71, 82, 93, 104 (as on 2 Dec);
  - grape 3, 7, 16, 23, 28, 34, 64, 69, 70, 73 (as on 30 Nov and 2 Dec; **not fresh**, see
    `runs/2026-12-02_piper_grape_retention.md` §1).
- **Order (blocked, the user's choice):** e999 on sausage 13:11–13:35, carrot 13:47–14:02, grape 14:11–14:25; then
  sausage alone 14:43–14:57. Any drift over the session falls on sausage alone against e999.
- **Counting:** one run per model per scene; the first run on each scene counts; repeats are reported, not counted.
  - **Sausage:** two steps scored apart: the sausage in the pan, then the lid covering the pan when the arm is home.
    Success = both. (The form's fields are named "in pot" and "lid on pot".)
  - **Carrot:** released inside the pot and still there when the arm is home.
  - **Grape:** released on the plate and still on it when the arm stops.
- **Light:** daytime, 13:11–14:57; 42 of 44 runs annotated "no sun" (132241 not annotated, 142018's note is about
  the grape) (§6). The 2 Dec references ran after dark.
- **No count was predicted.** The one prediction made (e999 releases the carrot most reliably of the three
  variants) is untested: e99 and e995 did not run.

## 3. Sausage

Times from the run's start; "lid hold" = from closing on the knob to the opening that lets the lid go; "partial" =
openings before that one after which the gripper closed on the knob again. Demo values for the same episode in brackets.

**e999, 13:11–13:35**

| Run | Scene | Run time | Sausage grasp | Lid hold | Partial | In pan | Lid on | Logs and frames |
|---|---|---|---|---|---|---|---|---|
| 131135 | 20 | 44.4 s | **20.8 s** (8.1) | 6.1 s (5.2) | 1 | ✓ | ✓ | hovered open over the sausage 7–21 s before closing |
| 131401 | 21 | 28.9 s | 5.9 s (7.4) | 5.2 s (5.5) | 0 | ✓ | ✓ | lid let go 33 mm from the demo's spot; it covers the pan |
| 131611 | 40 | 60.0 s (limit) | 4.8 s (7.3) | — | — | ✓ | **✗** | closed on the knob at 12.3 mm (knob 20 mm), opened 0.4 s later, then 9 closes on nothing; the lid never lifted |
| 131842 | 65 | 35.3 s | 6.7 s (6.3) | **13.9 s** (3.9) | 0 | ✓ | ✓ | |
| 132054 | 76 | 35.4 s | 5.1 s (5.3) | 8.8 s (5.7) | 1 | ✓ | **✗** | let go 30 mm from the demo's spot; the lid ended tilted on the rim, the sausage visible ("dropped") |
| 132241 | 78 | 54.2 s | 6.1 s (4.5) | **30.1 s** (5.3) | 3 | ✓ | ✓ | the lid held still over the pan 24–50 s (within 6 mm), then let go; no hand in view; **not annotated** |
| 132735 | 78 (repeat) | 32.1 s | 6.9 s | 6.7 s | 0 | ✓ | ✓ | not counted |
| 133022 | 93 | 24.5 s | 6.0 s (5.9) | 4.9 s (4.0) | 1 | ✓ | ✓ | |
| 133149 | 102 | 27.3 s | 5.5 s (5.3) | 6.2 s (4.0) | 1 | ✓ | ✓ | |
| 133323 | 107 | 29.4 s | 6.0 s (5.3) | 6.5 s (4.3) | 1 | ✓ | ✓ | lid checked in the frames after the release (the arm hides it at the end) |
| 133458 | 115 | 30.5 s | 6.2 s (5.9) | 7.2 s (4.4) | 0 | ✓ | ✓ | |

**Sausage in the pan 10 of 10, lid on the pan 8 of 10: success 8 of 10.** Run 132241 was left unannotated; the logs
and frames show both steps done, and the user decided to count it ("No, count it") after asking whether anything had
happened in it.

**Sausage alone, 14:43–14:57**

| Run | Scene | Run time | Sausage grasp | Lid hold | Partial | In pan | Lid on | Logs and frames |
|---|---|---|---|---|---|---|---|---|
| 144332 | 20 | 33.4 s | 7.7 s (8.1) | 5.6 s (5.2) | 0 | ✓ | ✓ | held the sausage at 55 mm (the others 38–39): across it |
| 144531 | 21 | 28.4 s | 6.1 s (7.4) | 5.4 s (5.5) | 1 | ✓ | ✓ | lid let go 40 mm from the demo's spot; it covers the pan |
| 144701 | 40 | 24.7 s | 5.2 s (7.3) | 4.9 s (5.5) | 0 | ✓ | ✓ | |
| 144824 | 65 | 25.3 s | 6.1 s (6.3) | 4.5 s (3.9) | 0 | ✓ | ✓ | |
| 144937 | 76 | 60.0 s (limit) | 4.9 s (5.3) | never | 0 | ✓ | **✗** | carried the lid over the pan by the base, (121, −133, 155) mm, and held it there 20–60 s; the command never opened |
| 145139 | 78 | 27.2 s | 6.0 s (4.5) | 6.1 s (5.3) | 0 | ✓ | ✓ | |
| 145258 | 93 | 37.6 s | **18.3 s** (5.9) | 4.3 s (4.0) | 0 | ✓ | ✓ | stalled by the sausage with the gripper shut 4–16 s (creeping 35 mm), then opened and grasped |
| 145422 | 102 | 27.6 s | 5.6 s (5.3) | 5.0 s (4.0) | 2 | ✓ | ✓ | |
| 145547 | 107 | 24.9 s | 4.5 s (5.3) | 5.2 s (4.3) | 0 | ✓ | ✓ | |
| 145701 | 115 | 25.5 s | 5.7 s (5.9) | 4.7 s (4.4) | 0 | ✓ | ✓ | |

**Sausage in the pan 10 of 10, lid on the pan 9 of 10: success 9 of 10.**

| | e999 | Sausage alone | Demos (these 10) |
|---|---|---|---|
| **Success** (first run per scene) | **8 / 10** (40, 76 not) | **9 / 10** (76 not) | — |
| Run time, median | 32.9 s | 27.4 s | — |
| Lid hold, median (released lids) | 6.5 s (4.9–30.1) | 5.0 s (4.3–6.1) | 4.8 s (3.9–5.7) |
| Partial openings before the lid's release | 6 of 9 lids | 2 of 9 | 0 of 10 |
| Held without ever releasing the lid | 0 | 1 (76) | — |
| Long stall before the sausage grasp | 1 (20: 13 s, gripper open) | 1 (93: 12 s, gripper shut) | — |

- **One discordant scene (40).** As with carrot on 2 Dec (alone 10, GPM 9), one in ten does not separate the two.
- **Scene 76 failed for both,** differently: the pan stands by the robot's base, and the lid has to be put down there.
- **Grasps:** every sausage grasp held 38–39 mm (sausage alone on 20: 55 mm); every knob grasp held 19.8–20.5 mm except
  e999's on 40 (12.3 mm).

## 4. Carrot (e999, served with `--task carrot_pot_trim2_ho10_336`)

Measures as in `runs/2026-12-02_piper_grape_retention.md` §3 (reimplemented in `pick_place_events.py`): grasp = the
close; held = width 1–2 s after it; release = the first tick after grasp + 1 s where the width exceeds held + 10 mm;
arrive = the first tick after the grasp within 20 mm (x, y) of the release point; wait = release − arrive.

| Run | Scene | Run time | Grasp (held) | Wait | Release z, widest | Placed | Logs and frames |
|---|---|---|---|---|---|---|---|
| 134740 | 5 | 17.8 s | 6.5 s (40 mm) | **6.0 s** (2.9) | 175 (175), 99 mm | ✓ | the command started to open three times before the release |
| 134930 | 16 | 14.5 s | 6.8 s (40) | 1.3 s (1.9) | 164 (177), 99 | ✓ | |
| 135048 | 27 | 60.0 s (limit) | 7.2 s (39) | never | — | **✗** | at the pot by 8.7 s, then held still at (322, −122, 170) mm to the limit; the command reached 41–45 mm three times, the width 42 mm at most; the carrot still in the fingers at the end |
| 135245 | 38 | 15.5 s | 5.5 s (40) | 2.9 s (2.1) | 162 (177), 99 | ✓ | |
| 135402 | 49 | 15.1 s | 5.9 s (40) | 3.1 s (1.4) | 169 (179), 99 | ✓ | |
| 135506 | 60 | 15.0 s | 5.1 s (40) | 2.8 s (2.3) | 177 (178), 99 | ✓ | |
| 135640 | 71 | 19.4 s | 6.9 s (40) | 2.3 s (1.9) | 178 (178), **50** | ✓ | opened partway; the carrot fell in |
| 135830 | 82 | 17.4 s | 6.4 s (40) | 3.5 s (1.8) | 167 (178), 99 | ✓ | |
| 135939 | 93 | 15.9 s | 5.6 s (40) | 1.5 s (1.9) | 174 (174), 99 | ✓ | |
| 140101 | 104 | 22.7 s | 5.2 s (**0**) | — | 166, 99 | ✓ | the first close caught nothing (it bumped the carrot, as annotated); regrasp at 10.5 s (35 mm), released at 16.3 s |
| 140236 | 104 (repeat) | 14.1 s | 4.8 s (40) | 2.9 s | 169, 99 | ✓ | not counted ("redo … for making samples same") |

**Placed 9 of 10.** Waits on the eight clean releases 1.3–6.0 s, median 2.9 (demos of the same scenes 1.4–2.9,
median 1.9).

| | Carrot alone, 2 Dec | GPM `stage1.pt` (grape → carrot), 2 Dec | **e999 `stage2.pt` (→ sausage), today** |
|---|---|---|---|
| Placed | 10 / 10 | 9 / 10 (27 held) | **9 / 10 (27 held)** |
| Partial release (carrot fell in) | 5, 60, 71 | 38, 49, 71 | 71 |

- **The same scene failed the same way:** on 27 both GPM models held the carrot over the pot to the limit, within 25 mm
  of each other ((331, −105, 180) on 2 Dec).
- **Offline, e99's `stage2.pt` was the model expected to hold carrot back** (never released 79 % on carrot's held-out
  demos); e999 was the variant that fixed it offline (35 %). e99 has not run on the arm, so the fix is not tested
  there; what is shown is that e999 after sausage does carrot like the model before sausage.

## 5. Grape (e999, served with `--task new_grape_plus_trim2_ho10_336`)

| Run | Scene | Run time | Grasp (held) | Wait | Release z | Placed | Logs and frames |
|---|---|---|---|---|---|---|---|
| 141156 | 3 | 19.7 s | 6.7 s (47 mm) | 5.9 s (2.3) | 122 (109) | ✓ | |
| 141258 | 7 | 27.1 s | 16.5 s (50) | — | 121 | ✓ | the half-open gripper pushed the grape ~200 mm along the table with one finger (4–12 s), closed beside it at 12.8 s, grasped it at 16.5 s, placed it at 22.3 s |
| 141408 | 7 (repeat) | 17.5 s | 5.5 s (50) | 5.4 s | 124 | ✓ | not counted ("will repeat to have a clear roll out") |
| 141506 | 16 | 18.1 s | 6.4 s (51) | 3.8 s (3.1) | 132 (112) | ✓ | |
| 141620 | 23 | 18.6 s | 5.6 s (51) | 4.7 s (2.1) | 127 (126) | ✓ | held to the limit on 2 Dec |
| 141720 | 28 | 19.0 s | 6.3 s (52) | 3.5 s (2.5) | 123 (125) | ✓ | |
| 141817 | 34 | 17.9 s | 5.8 s (50) | 4.6 s (3.3) | 123 (115) | ✓ | |
| 141918 | 64 | 22.2 s | 6.0 s (50) | **9.8 s** (3.1) | 119 (112) | ✓ | |
| 142018 | 69 | 38.0 s (stopped by the user) | — | — | — | **✗** | came down beside the grape with the gripper shut; as it opened (~4.8 s) a finger knocked the grape away, out of the wrist view by 5.9 s; it closed on nothing at ~13 s, hovered empty 14–30 s, went down and opened again 32–38 s; the grape ended at the table's right edge ("moved out of view") |
| 142141 | 69 (repeat) | 41.5 s (stopped) | ~9 s (46) | — | 130 | ✗ | let go at the plate's edge at 16.5 s, went down again and closed at 2 mm; the last front frame shows the grape under the gripper; not counted |
| 142318 | 70 | 60.0 s (limit) | 5.3 s (50) | never | — | **✗** | held the grape over the plate's edge at (240, 83, ~130) mm, 8–60 s; the command reached 18.5 mm at most |
| 142504 | 73 | 15.7 s | 5.9 s (51) | 3.5 s (1.8) | 131 (116) | ✓ | |

**Placed 8 of 10.**

| | shift8 (F1 grape model), 30 Nov | GPM `stage1.pt`, 2 Dec | **e999 `stage2.pt`, today** |
|---|---|---|---|
| Placed | 9 / 10 (69 held) | 8 / 10 (23, 70 held) | **8 / 10 (69 pushed away, 70 held)** |
| Wait, released runs | — | 3.0–37.7 s; 3: 10.0, 7: 37.7, 34: 17.9 | 3.5–9.8 s, median 4.6 (demos 1.8–3.3) |
| Release z | 106–119 | 124–152 | 119–132 |

- **70 held to the limit again,** as on 2 Dec; 23, held on 2 Dec, placed today.
- **The waits were shorter and the releases lower than on 2 Dec,** on the scenes both placed (3: 5.9 against 10.0 s;
  34: 4.6 against 17.9; 64: 9.8 against 6.4). Model and day are confounded: 2 Dec ran after dark, today in daylight
  (the 2 Dec release swap found the hover pose, as the wrist camera sees it, behind the day difference).
- **69 is a different failure from before:** no grasp at all, after a finger knocked the grape away as the gripper
  opened.

## 6. Checks

- **Model and task, every run:** the served checkpoint's sha256, `task_override` (carrot and grape served from a
  checkpoint whose own task is sausage), the instruction and the held-out list are in each run's meta; all match the
  plan above.
- **Scenes:** each run's first front frame blended with its demo's frame 0 (`*scenes_*.jpg`): objects in place in all 44
  runs, including both runs on each repeated scene.
- **Outcomes:** every annotated run agrees with the logs and frames. The wrist frames after each release show the
  object in the pan, pot or on the plate; the last front frame, or the frames just after the lid release, show the lid
  on the pan (`outcomes_*.jpg`, `lid_crops*.jpg`). Two differences from the forms, both settled above: 132241 not
  annotated (counted), and "in pot" ticked on carrot 27 and grape 70, where the object was held at the target, not
  released (not placed).
- **Light** (`light_check.py`, the whole visible table in each run's first frame against every demo's frame 0, the
  measures of `runs/2026-12-02_piper_carrot_rollouts.md` §4):

  | | demos: grey / sharp edges / ramp residual | today's runs |
  |---|---|---|
  | sausage (126 demos, 21 runs) | 146.9–156.5 / 0.003–0.023 / 0.051–0.072 | 148.5–158.2 / 0.008–0.021 / 0.046–0.062 |
  | carrot (114, 11) | 147.7–157.0 / 0.003–0.015 / 0.052–0.072 | 150.0–156.3 / 0.006–0.016 / 0.050–0.063 |
  | grape (90, 12) | 148.3–157.1 / 0.000–0.001 / 0.045–0.052 | 151.6–158.5 / 0.001–0.001 / 0.044–0.048 |

  Eight runs are up to 1.7 grey levels brighter than the brightest demo, four have edge shares up to 0.001 above the
  demos' largest: at the edge of the demos' range, no sun stripes.
- **Execution:** no inference failed. Latency p50 59.5–62.4 ms; max 114–121 ms in the first run of each server, ≤ 83.3 ms
  otherwise. The limiter acted on 3.2–12.6 % of ticks. Ends: back at the start pose, the 60 s limit (sausage e999 40,
  sausage alone 76, carrot 27, grape 70), or stopped from the Policy tab (both runs on grape 69).

## 7. What it shows, and what not

- **Shown:** on the arm, the e999 model after three tasks does each task on its held-out scenes, first try, at about
  the rate of the models it is compared with:
  - sausage 8 of 10 against sausage alone 9;
  - carrot 9 of 10, as the model before sausage (carrot alone 10);
  - grape 8 of 10, as the model before sausage (the F1 grape model 9).
- **The common failure is at the target:** a hold without releasing (carrot 27, grape 70, the lid on sausage 76 for
  sausage alone) or a late release (e999's lids: partial openings on 6 of 9, holds of 14 and 30 s). It also appears in
  the single-task models (shift8 on grape 69, 30 Nov; sausage alone on 76).
- **Not shown:**
  - **the choice among e99, e995 and e999:** only e999 ran, so the arm has not compared the thresholds the 6 Dec
    decision asked it to compare;
  - a difference between e999 and the reference on any task: one discordant scene at most;
  - forgetting caused by sausage: no seq_ft contrast; carrot and grape are compared with the model before sausage on
    another day and in other light;
  - whether the lid hesitation comes from the continual training: 9 lids each, blocked order;
  - more than one run per scene, a second seed, sun.
- **The grape and carrot scenes are not fresh:** grape's ran in at least two earlier sessions (30 Nov, 2 Dec), carrot's
  in one (2 Dec, both models).

## 8. Next

- **Open, from the 6 Dec decision:** e99 and e995 on the same 30 scenes, to complete the threshold sweep. Not
  decided today.
- The same-scene instruction test (all three objects in view, one start pose) has still not run.

## 9. Files

```
results/piper_rollouts/2026-12-07/
  1311…–1335…_rollout/        # e999, sausage (11 runs; 132735 repeats 78)
  1347…–1402…_rollout/        # e999, carrot (11; 140236 repeats 104)
  1411…–1425…_rollout/        # e999, grape (12; 141408 repeats 7, 142141 repeats 69)
  1443…–1457…_rollout/        # sausage alone (10)
  diag/
    light_check.py, light.json                       # §6 light, all 44 runs against each task's demos
    sausage_e999/  sausage_events.py, sausage_sheets.py, sausage_events.json,
                   scenes_*.jpg, outcomes_*.jpg, lid_crops*.jpg, r132241_timeline.jpg
    sausage_alone/ the same for sausage alone (sausage_alone_events.json)
    carrot_e999/   pick_place_events.py, pick_place_sheets.py, carrot_events.json, carrot_scenes_*.jpg, carrot_outcomes_*.jpg
    grape_e999/    the same for grape, plus r141258_timeline.jpg, r142018_timeline.jpg, r142018_approach.jpg
```
