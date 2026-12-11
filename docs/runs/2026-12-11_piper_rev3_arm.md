# Piper on the arm (Fri 11 Dec): the reverse-order GPM e999 model (sausage → carrot → grape) placed 23 of 30 on the three tasks' held-out scenes: grape 10, carrot 9, sausage 4 (the forward order on 7 Dec: 8, 9, 8); sausage, learned first, mostly lost the order of its two steps

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). The first arm session of the three-task
reverse run. The user ran the arm. Claude checked every run afterwards from its logs and frames, not only from the
annotations. No separate offline record was written: the offline numbers are in §1.
- **Zero-shot:** replan 8 and blending off in every run (`execute_k` 8, `blend_s` 0). No robot-side action changes.
  PiperStudio's limits are as in its config: first jump 0.15 rad, J5 0.35, J6 0.5; 60 s per run.
- **Code:** flowcl `5ff58b0` on `piper-table2` (serving code last changed in `d674a7c`). PiperStudio `0fbe50b`, clean
  (`dirty: false` in all 38 runs).
- **Serving:** by hand with `scripts/hw/serve_piper.py`, one server at a time in tmux `rev3_<task>`. Sausage and carrot
  were served with `--task`. Grape, the checkpoint's own last task, was served with the defaults. PiperStudio was
  reconnected at each switch (`POST /api/policy/connect`).
  - Before the first run, the Policy tab still showed 10 Dec's pot_stove server (`bddd38c2…`). PiperStudio keeps the
    last server's metadata until it reconnects. It was reconnected at 12:32, before any run. Every run's meta carries
    the rev3 checkpoint (§7).
- **Logs:** `results/piper_rollouts/2026-12-11/` (38 runs, copied from `~/piper_rollouts/2026-12-11`). Checks are in
  `diag/` (§7, §10).
  - Request logs: `results/piper_serve/piper_sausage_carrot_grape__gpm_projected_adam_e999__seed0__stage2{__task_sausage_pan_lid_trim2_ho10_336,__task_carrot_pot_trim2_ho10_336,}/`.
    Sausage's log holds both sausage servers' requests (12:28 and 13:13).

## 1. The model (offline, 10–11 Dec)

- **Run:** `results/piper_cl/piper_sausage_carrot_grape__gpm_projected_adam_e999__seed0`, curriculum
  `configs/curriculum/piper_sausage_carrot_grape.yaml`, queue `scripts/queue_piper_rev3.sh` (both `5ff58b0`).
  - Window `gpu_window_1210_1716`, deadline Fri 10:00. Training ran 17:17 Thu – 05:15 Fri (rc 0), the ten checks
    05:15–05:34, then "QUEUE DONE ok" and "WINDOW DONE piper=0 gpu_idle=yes". `results/piper_queue/rev3/ready_check.py`
    said READY.
- **Stages:**
  - **Stage 0, sausage:** the sausage-alone `final.pt` (`020c935e…`, 72,400 steps, the shift8 recipe), adopted
    untrained. Its normalisation stats are frozen for the later tasks; the stats gate passed
    (`results/piper_sausage/stats_fit_rev3.json`).
  - **Stage 1, carrot:** 36,200 steps.
  - **Stage 2, grape:** 36,200 steps. `stage2.pt` sha256 `fc9a95b913fba7e2…`.
  - GPM settings as the forward e999 model: the first task's memory at eps 0.95, later tasks at 0.999. The forward
    model reached the same settings by rebuilding carrot's memory at 0.999 on resume (`memory_rebuild.json`).
- **Held-out offline error** (joint MAE over the executed 8 ticks, rad / gripper mm; each task's 10 held-out demos):

  | Task | Sausage alone (rev3's stage 0) | Rev3 `stage1.pt` | **Rev3 `stage2.pt`** | Forward e999 `stage2.pt` (7 Dec) | Holding the state |
  |---|---|---|---|---|---|
  | sausage | 0.0254 / 4.88 | 0.0269 / 5.34 | **0.0277 / 5.20** | 0.0243 / 5.11 | 0.048 |
  | carrot | — | 0.0266 / 5.72 | **0.0272 / 6.30** | 0.0275 / 5.80 | 0.054 |
  | grape | — | — | **0.0284 / 5.79** | 0.0303 / 7.07 | 0.048 |

  - Sausage's error rose 9 % across the two later stages (0.0254 → 0.0277), most of it during carrot. It ends 14 %
    above the forward model's sausage. Carrot is level with the forward model. Grape is 6 % below it.
- **The other checks** (each run folder's `relight_check_<task>.json`, `start_check_grape.json`,
  `release_check/pair_carrot.json`):
  - **Relight:** relit frames left the error unchanged on all three tasks (within 0.0002). Openings came a chunk late
    on 2 of sausage's 10 scenes (78, 93), 1 of carrot's (93) and 5 of grape's (3, 28, 64, 69, 70).
  - **Grape's start:** it left home within 6 s in all sun and demo-light starts, and in 94 % of the transition starts.
  - **Carrot's release across grape's stage:** "deferral worse after grape"; release initiation +1.00 tick
    [+0.46, +1.57] (stage 2 − stage 1).

## 2. The session, as set before the runs

- **Initial conditions:** each task's 10 held-out episodes, set up from the recorded first frame on the Policy tab:
  - sausage 20, 21, 40, 65, 76, 78, 93, 102, 107, 115;
  - carrot 5, 16, 27, 38, 49, 60, 71, 82, 93, 104;
  - grape 3, 7, 16, 23, 28, 34, 64, 69, 70, 73.

  These are 7 Dec's scenes, so the comparison with the forward model is scene by scene. They are not fresh: sausage's
  ran on 7 and 10 Dec, carrot's on 2, 7 and 10 Dec, grape's on 30 Nov and 2, 7 and 10 Dec.
- **Order (blocked):**

  | Task | Time |
  |---|---|
  | sausage | 12:35–12:52 |
  | carrot 5, 16 | 13:10–13:12 |
  | sausage, sun reruns of six failed scenes | 13:15–13:23 |
  | carrot 27–104 | 13:24–13:44 |
  | grape | 13:50–14:00 |

- **Counting:** as on 7 Dec. One run per scene, and the first run on each scene counts. Repeats are reported, not
  counted.
  - **Sausage:** both steps, the sausage in the pan and the lid covering the pan. **Carrot:** the carrot is in the pot.
    **Grape:** the grape is on the plate.
  - **One exception, the user's decision:** carrot 82 is counted by its rerun, which placed ("use 82 as success",
    13:49). By the first-run rule it would be a failure.
  - **The sausage sun reruns** were asked for to "test 1-2 failed episodes under sun". They are reported apart (§3)
    and are not counted.
- **Light:** daytime. The forms say "no sun" on the first sausage block and on grape, "with sun" on the sausage reruns,
  and nothing on carrot. The frames show sun on the table from 13:10 to 13:38 (§7).
- **No count was predicted.**

## 3. Sausage (served with `--task sausage_pan_lid_trim2_ho10_336`)

What each close landed on, from `grasp_targets.py`: the sausage held at 38–39 mm, the lid's knob at about 20 mm, an
empty close at 0. Positions are compared with the demo of the same scene.

**First runs, 12:35–12:52 ("no sun")**

| Run | Scene | Run time | Sausage grasp (held) | Into the pan | Lid grasp | Lid on | What happened |
|---|---|---|---|---|---|---|---|
| 123537 | 20 | 43.6 s | 6.5 s (**55 mm**, across it) | ✓ | 24.0 s | ✓ | held across, as sausage alone did on 20 on 7 Dec |
| 123713 | 21 | 60.0 s (limit) | 6.6 s (39) | in the pan, never let go | — | ✗ | carried it into the pan and held it there from ~12 s to the limit, 11 mm (x, y) from the demo's release point (`tl_123713_21.jpg`); the form ticks "in pan" |
| 123907 | 40 | 41.4 s | 6.1 s (39) | ✓ | 29.3 s | ✓ | 18 s between letting the sausage go and gripping the knob (demo 7 s) |
| 124045 | 65 | 20.2 s | 7.8 s (39) | ✓ | never | ✗ | let go in the pan, four short closes there, then home at 20 s |
| 124217 | 76 | 60.0 s (limit) | 5.3 s (37), lost after 0.8 s | ✗ | — | ✗ | dropped it 38 mm up; 12 more closes 80–130 mm from where the demo grasped it, none carried it |
| 124409 | 78 | 60.0 s (limit) | 5.8 s (**23**) | ✗ | 12.5 s | ✗ | carried the sausage 136 mm, let it go beside the lid, then held the lid from 12.5 s to the limit, 48 mm from the pan |
| 124606 | 93 | 60.0 s (limit) | never | ✗ | 6.6 s | ✗ | went straight to the lid and held it to the limit; the sausage untouched |
| 124811 | 102 | 27.8 s | 5.3 s (39) | ✓ | 17.6 s | ✓ | |
| 124950 | 107 | 60.0 s (limit) | 6.6 s (39) | over the pan, never let go | — | ✗ | held the sausage 25 mm from the demo's release point from ~12 s to the limit |
| 125149 | 115 | 28.0 s | 5.8 s (39) | ✓ | 18.5 s | ✓ | |

**Sausage in the pan 6 of 10 by the forms (5 by the frames, since 21's was still in the gripper); lid on the pan 4 of
10: success 4 of 10** (20, 40, 102, 115).
- **The forms:** 65 was annotated twice, 3 s apart, first "success", then "lid ✗"; the second stands. 76 was left
  unannotated; after the user saw its frames ("both fail"), Claude annotated it as a failure through PiperStudio's
  API at 12:58.

**Sun reruns of the six failed scenes, 13:15–13:23 ("with sun"; not counted)**

| Run | Scene | Run time | Sausage grasp (held) | Into the pan | Lid grasp | Lid on | What happened |
|---|---|---|---|---|---|---|---|
| 131528 | 21 | 51.3 s | 8.8 s (38) | ✓ | 30.7 s | ✓ | |
| 131720 | 65 | 16.1 s | 6.3 s (39) | ✓ | never | ✗ | home at 16 s |
| 131827 | 76 | 14.6 s | 5.8 s (39) | ✓ | never | ✗ | home at 15 s |
| 131921 | 78 | 60.0 s (limit) | never (a 0.3 s close 50 mm from it) | ✗ | 16.6 s | on the **empty** pan | put the lid on the pan without the sausage; empty closes to the limit |
| 132122 | 93 | 16.4 s | 7.2 s (39) | ✓ | never | ✗ | home at 16 s |
| 132223 | 107 | 25.5 s | 7.1 s (39) | ✓ | never | ✗ | home at 26 s |

**1 of 6** (21). The sausage reached the pan in 5 of 6.

**What the 16 sausage runs show**
- **The sausage grasp held:** 37–39 mm in 12 of 16 runs, and across it at 55 mm in one more (20).
- **The failures are mostly in the order of the two steps, not in either grasp:**
  - **home after the first step, no try at the lid:** 5 runs (65 twice, and 76, 93, 107 in sun), each 15–26 s long
    against 28–51 s for the successes;
  - **the lid before the sausage was in the pan:** 3 runs (78 and 93 first, 78 in sun);
  - **the sausage held over or in the pan to the limit, never released:** 2 runs (21, 107 first);
  - **the sausage dropped:** 1 run (76 first).
- **The same close follows the sausage's release in successes and failures.** After letting the sausage go, the
  gripper closes at the pan in every run that got that far, as the demos do about 1 s after their release. After that
  close it goes to the lid in the five successes and home in the five early returns.

**Sausage per scene, against 7 Dec (first runs)**

| Scene | Sausage alone, 7 Dec | Forward e999, 7 Dec | **Rev3, today** | Rev3, sun rerun |
|---|---|---|---|---|
| 20 | ✓ | ✓ | ✓ | — |
| 21 | ✓ | ✓ | ✗ held in the pan | ✓ |
| 40 | ✓ | ✗ knob gripped at 12 mm, lid never lifted | ✓ | — |
| 65 | ✓ | ✓ | ✗ home after the pan | ✗ home after the pan |
| 76 | ✗ lid held over the pan | ✗ lid tilted | ✗ dropped | ✗ home after the pan |
| 78 | ✓ | ✓ | ✗ lid first | ✗ lid on the empty pan |
| 93 | ✓ | ✓ | ✗ lid first | ✗ home after the pan |
| 102 | ✓ | ✓ | ✓ | — |
| 107 | ✓ | ✓ | ✗ held over the pan | ✗ home after the pan |
| 115 | ✓ | ✓ | ✓ | — |
| **Success** | **9 / 10** | **8 / 10** | **4 / 10** | 1 / 6 |

- **Discordant scenes, forward against rev3:** 5 placed only by forward (21, 65, 78, 93, 107), 1 only by rev3 (40).
  Exact McNemar, two-sided: p = 0.22. On the totals (4 / 10 against 8 / 10), Fisher's exact test: p = 0.17.
- **The forward model's sausage failures on 7 Dec were in the lid step** (a 12 mm knob grip on 40; a tilted lid on
  76). Rev3's are mostly in which step comes next.

## 4. Carrot (served with `--task carrot_pot_trim2_ho10_336`), 13:10–13:44

Measures as on 7 Dec (`pick_place_events.py`): grasp = the close; held = the width 1–2 s after it; release = the first
tick after grasp + 1 s where the width exceeds held + 10 mm; wait = release − arrival at the release point. Demo values
for the same scene are in brackets.

| Run | Scene | Run time | Grasp (held) | Wait | Release | Placed | Logs and frames |
|---|---|---|---|---|---|---|---|
| 131045 | 5 | 15.7 s | 6.7 s (39 mm) | — | partial: jaws shut on nothing at 12.1 s | ✓ | sun |
| 131157 | 16 | 12.1 s | 5.4 s (40) | — | partial: at 10.0 s | ✓ | sun |
| 132441 | 27 | 25.4 s | 6.4 s (40) | — | partial: at 20.1 s | ✓ | sun; at the pot about 9 s, the command opening a little several times, before the carrot fell in; forward held it to the limit here on 7 Dec |
| 132549 | 38 | 15.0 s | 5.4 s (40) | 2.0 s (2.1) | z 179 (177), widest 99 | ✓ | sun |
| 132834 | 49 | 15.2 s | 6.1 s (38) | 2.1 s (1.4) | z 175 (179), 99 | ✓ | sun |
| 132931 | 60 | 15.5 s | 7.0 s (40) | 2.6 s (2.3) | z 170 (178), **55** | ✓ | sun; opened partway, the carrot fell in |
| 133028 | 71 | 16.4 s | 6.3 s (40) | 1.6 s (1.9) | z 177 (178), 99 | ✓ | sun |
| 133801 | 82 | 60.0 s (limit) | never | — | — | **✗** | sun; came down open over the carrot by 7 s and hovered there to the limit, never closing |
| 133941 | 93 | 36.5 s (J3) | — | — | — | **✗** | closes beside the carrot; it held it at 41 mm at 21 s and reopened; drifted about 120 mm away, open, until PiperStudio stopped it: J3 at −2.869 rad, outside −2.834…−0.066 |
| 134105 | 82, rerun | 15.9 s | 7.0 s (39) | 2.5 s (1.8) | z 168 (178), 99 | ✓ | **counted, by the user's decision** |
| 134154 | 93, rerun | 49.5 s (stopped) | — | — | — | ✗ | not counted; hovered open around the carrot, three closes on nothing (21, 33, 43 s); stopped from the Policy tab |
| 134326 | 104 | 17.9 s | 5.6 s (40) | **5.7 s** (1.7) | z 170 (168), 99 | ✓ | |

**Placed 9 of 10 as counted (93 not); 8 of 10 by first runs (82, 93 not).**
- **The partial releases** (`carrot/loosen_drops.txt`, `rev3_carrot_outcomes_0.jpg`): on 5, 16 and 27 the command
  opened to 49–54 mm for a moment, the grip loosened from 40 mm, the carrot fell, and the jaws shut on nothing. The
  gripper was then 6–18 mm (x, y) from the demo's release point and at its height. The frames show each carrot in the
  pot. The release measure counts none of these as a release, because the width never rose 10 mm above the held 40.
  With 60 (widest 55 mm), 4 of the 9 placements were partial releases.

| | Carrot alone, 2 Dec | Forward e999 `stage2.pt`, 7 Dec | **Rev3 `stage2.pt`, today** |
|---|---|---|---|
| Placed (first runs) | 10 / 10 | 9 / 10 (27 held) | **8 / 10** (82 never closed, 93 never carried); 9 as counted |
| Partial release (carrot fell in) | 5, 60, 71 | 71 | 5, 16, 27, 60 |
| Wait, releases the measure finds | — | 1.3–6.0 s, median 2.9 (8 runs) | 1.6–5.7 s, median 2.3 (6 runs) |

- **Offline, carrot's release was deferred after grape's stage** (+1.00 tick, §1). On the arm, the releases were
  more often partial than on 7 Dec, and the waits were no longer. This is a description, not a link: the 7 Dec
  session had no sun.

## 5. Grape (the checkpoint's own task, served with the defaults), 13:50–14:00 ("no sun")

| Run | Scene | Run time | Grasp (held) | Wait | Release z | Placed |
|---|---|---|---|---|---|---|
| 135032 | 3 | 13.9 s | 5.4 s (51 mm) | 1.6 s (2.3) | 104 (109) | ✓ |
| 135124 | 7 | 14.5 s | 5.2 s (50) | 2.8 s (1.9) | 114 | ✓ |
| 135234 | 16 | 16.5 s | 5.7 s (49) | 2.6 s (3.1) | 117 (112) | ✓ |
| 135409 | 23 | 19.8 s | 6.9 s (51) | 4.8 s (2.1) | 121 (126) | ✓ |
| 135501 | 28 | 20.0 s | 6.6 s (48) | **7.0 s** (2.5) | 113 (125) | ✓ |
| 135613 | 34 | 15.5 s | 6.0 s (50) | 1.7 s (3.3) | 106 (115) | ✓ |
| 135738 | 64 | 13.5 s | 5.1 s (50) | 3.0 s (3.1) | 111 (112) | ✓ |
| 135827 | 69 | 15.4 s | 5.9 s (**72**) | 2.5 s (3.3) | 122 (112) | ✓ |
| 135921 | 70 | 14.5 s | 5.0 s (51) | 2.6 s (3.7) | 113 (116) | ✓ |
| 140009 | 73 | 15.6 s | 6.6 s (50) | 1.5 s (1.8) | 123 (116) | ✓ |

**Placed 10 of 10, all first runs.** Waits 1.5–7.0 s, median 2.6 (demos of the same scenes 1.8–3.7, median 2.8).

| | F1 grape model (shift8), 30 Nov | Forward e999 `stage2.pt`, 7 Dec | **Rev3 `stage2.pt`, today** |
|---|---|---|---|
| Placed | 9 / 10 (69 held) | 8 / 10 (69 knocked away, 70 held) | **10 / 10** |
| Wait, released runs | — | 3.5–9.8 s, median 4.6 | 1.5–7.0 s, median 2.6 |
| Release z | 106–119 | 119–132 | 104–123 |

- **Offline relight flagged late openings on five grape scenes** (3, 28, 64, 69, 70). On the arm all five released,
  with waits of 1.6–3.0 s except 28 (7.0 s).
- **Grape's budget was 20 % smaller than the F1 model's** (36,200 steps against 45,000, §8).

## 6. The three tasks together

| Task | Its place in rev3 | **Rev3, today** | Forward e999, 7 Dec (its place) | Single-task model |
|---|---|---|---|---|
| sausage | 1st | **4 / 10** | 8 / 10 (3rd) | 9 / 10 (7 Dec) |
| carrot | 2nd | **9 / 10** (8 by first runs) | 9 / 10 (2nd) | 10 / 10 (2 Dec) |
| grape | 3rd | **10 / 10** | 8 / 10 (1st) | 9 / 10 (30 Nov) |
| **Total** | | **23 / 30** | **25 / 30** | |

Fisher's exact test on the totals: p = 0.75. Per task, grape 10 / 10 against 8 / 10: p = 0.47.

## 7. Checks

- **Model and task, every run:** each run's meta holds the served checkpoint's sha256 (`fc9a95b913fb…` in all 38),
  the `task_override`, the instruction and the held-out list. All are as planned; all 38 runs were held-out scenes.
- **Scenes** (`diag/scene_diff.py`, `scene_diff.txt`; sheets `*scenes_*.jpg`): each run's first front frame was set
  against its demo's frame 0. The objects are in place in all 38 (checked by eye on the sheets).
- **Light:**
  - **Sun, from the frames:** the 14 runs from 13:10 to 13:38 differ from their demo's first frame by 15.6–19.1 grey
    levels on average; the other 24 runs by 2.9–8.4. The frames of those 14 show window-shadow stripes on the table
    (`rev3_carrot_scenes_0.jpg`, `sausage/scenes_3.jpg`). They are the six sausage reruns, marked "with sun", and
    carrot's first runs on 5–82, which the forms leave unmarked. **Carrot's first eight runs ran in sun, and placed 7.**
  - **`light_check.py`** (the 7 Dec measures on the whole visible table) does not separate the sun runs. They stay
    inside the demos' ranges, except that 3 carrot runs (131045, 132549, 133028) exceed carrot's largest sharp-edge
    share by ≤ 0.0011. Outside the ranges otherwise: grape 135032 is 0.7 grey levels brighter than the brightest grape
    demo, sausage 132223 is 0.1 darker than the darkest, and 6 runs fall below their task's smallest ramp residual by
    ≤ 0.0042 (sausage 123907, 124045, 124950; carrot 133941, 134154, 134326).
- **Outcomes against the forms:** checked against the event logs and, where they disagreed or were missing, the
  frames.
  - Sausage 21: "in pan" is ticked while the sausage was still in the gripper, in the pan. Success is unaffected.
  - Sausage 65 (two annotations) and 76 (annotated by Claude after the user's word): see §3.
  - Carrot 5, 16, 27: the event measure finds no release, but the frames show the carrot in the pot (§4).
- **Execution:**
  - No inference failed. Nine requests still in flight when a run ended were discarded.
  - Latency p50 was 58.9–61.4 ms. The max was 114.9–119.0 ms in 5 runs, each the first after a server start
    (123537, 131045, 131528, 132441, 135032), and ≤ 78.4 ms in the other 33.
  - The limiter acted on 3.5–19.7 % of ticks.
  - Ends: back at the start pose 29, the 60 s limit 7, PiperStudio's joint envelope 1 (133941), stopped from the
    Policy tab 1 (134154).

## 8. What it shows, and what not

- **Shown:**
  - **On the same 30 scenes, rev3 placed 23 and the forward model 25** (sausage 4 against 8, carrot 9 against 9,
    grape 10 against 8).
  - **Within rev3, success falls with how early the task was learned:** grape (last) 10, carrot 9, sausage (first) 4.
  - **Sausage mostly lost the order of its steps, not its grasps:** across 16 runs, 5 went home after the first step,
    3 went to the lid before the sausage was in the pan, and 2 held the sausage over the pan; the sausage grasp held at 37–39 mm in 12.
  - **Offline pointed the same way, by much less:** sausage's held-out error is 14 % above the forward model's, and
    grape's 6 % below. Neither number would have predicted 4 against 8.
  - **Sun did not rescue the failed sausage scenes:** 1 of 6 on rerun.
- **Not shown:**
  - **An effect of the task order.** One seed per order and 10 scenes per task. On sausage, the largest difference,
    p = 0.17 (Fisher) and 0.22 (McNemar on the 6 discordant scenes); on the totals, p = 0.75.
  - **That the order alone made the difference.** The two runs differ in more than the order:
    1. **Grape's budget:** 36,200 steps in rev3 against the 45,000 of the F1 grape model the forward run adopted. The
       curriculum allows only whole multiples of one stage's steps (`flowcl/data/curriculum.py`, `steps_factor`), and
       45,000 / 36,200 was rounded down to 1. The difference works against rev3, whose grape placed 10.
    2. **Normalisation:** rev3 uses sausage's frozen stats for every task, the forward run grape's.
    3. **How sausage was trained:** alone, then adopted as stage 0, in rev3; as GPM's stage 2, resumed from grape →
       carrot, in the forward run. Both 72,400 steps.
    4. **The day and the light:** 7 Dec had no sun; today 14 of 38 runs had sun (§7). The order within each session
       is blocked, so any drift falls on the later tasks.
  - **Fresh scenes:** every scene had run on the arm before (§2).
  - **Why sausage loses the step order.** In rev3 sausage is followed by two one-step tasks that end by going home
    after a single release (carrot, grape). Five early returns fit that, but one run cannot separate it from the other
    differences above.

## 9. Next

- **Seq_ft control (grape → carrot → sausage)**, planned for this weekend and the arm on Mon 14 Dec, against e999's
  `stage2.pt` on the same 30 scenes. Its budgets match the forward run (grape adopted from the 45,000-step F1 model,
  carrot 36,200, sausage 72,400), so it carries none of difference 1.
- The reverse four-task model (`piper_potstove_sausage_carrot_grape`, `stage3.pt`, `bddd38c2…`) on pot_stove's
  scenes, planned for today and not run.
- The Wasabi backup, after the session.

## 10. Files

```
results/piper_rollouts/2026-12-11/
  1235…–1251…_rollout/       # sausage, first runs (10)
  1315…–1322…_rollout/       # sausage, sun reruns of 21, 65, 76, 78, 93, 107 (not counted)
  1310…–1343…_rollout/       # carrot (12; 134105 is 82's counted rerun, 134154 93's rerun)
  1350…–1400…_rollout/       # grape (10)
  diag/
    pick_place_events.py, pick_place_sheets.py   # from 10 Dec; the sheets script now shows a run with no grasp
    light_check.py, light.json, timeline_sheet.py
    scene_diff.py, scene_diff.txt                # new: run start against demo frame 0, grey difference
    sausage/  sausage_events.py, sausage_events.json, grasp_targets.py, grasp_targets.txt,
              sausage_sheets.py, scenes_*.jpg, outcomes_*.jpg, strips.py, tl_123713_21.jpg
    carrot/   carrot_events.json, all_closes.py, loosen_drops.py, loosen_drops.txt, rev3_carrot_*.jpg
    grape/    grape_events.json, all_closes.py, rev3_grape_*.jpg
results/piper_arm_media/2026-12-11_rev3_sausage/   # videos and sheets of sausage 65 and 76 (first runs)
results/piper_cl/piper_sausage_carrot_grape__gpm_projected_adam_e999__seed0/   # the run, its checks (§1)
results/piper_queue/rev3/queue_20261210_171659/    # the queue's logs
```
