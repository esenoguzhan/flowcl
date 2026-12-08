# Piper push alone on the arm (Tue 8 Dec): 3 of 10 held-out scenes pushed to the plate; the other seven stalled at the pot, stopped short of the plate or faulted. The GPM push model was not run (the user's decision)

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). The first arm session of the fourth Piper
task, `push_pot_trim2_ho10_336` ("push the pot to the pink plate"). The offline side is in
`runs/2026-12-08_piper_push_offline.md`.
The user ran the arm and annotated the runs; Claude checked every run afterwards from its logs and frames.
- **Model:** push alone, `results/piper_push/shift8/single__piper__push_pot_trim2_ho10_336__seed0/checkpoints/final.pt`
  (`caea737edd30bcdf…`), served from the Policy tab (`serve_piper.py` defaults).
- **Zero-shot:** replan 8, blending off (`execute_k` 8, `blend_s` 0). No changes on the robot side, and no change to the
  policy's inputs (§4). PiperStudio's limits as in its config (first jump 0.15 rad, J5 0.35, J6 0.5; 60 s per run).
- **Code:** flowcl `f8d8ca5` on `piper-table2` (serving code last changed in `7742e25`); PiperStudio `0fbe50b`, clean
  (`dirty: false` in every run's meta).
- **Logs:** `results/piper_rollouts/2026-12-08/` (10 runs, copied from `~/piper_rollouts/2026-12-08`); request log
  `results/piper_serve/piper_push__shift8__single__piper__push_pot_trim2_ho10_336__seed0__final/`; checks in `diag/`
  (§7).

## 1. The session

- **Scenes:** push's 10 held-out episodes (5, 16, 27, 38, 60, 71, 82, 93, 104, 115), never trained on, set up from the
  recorded first frame on the Policy tab. One run per scene, in episode order, Tue 8 Dec 13:24–13:35.
- **Success:** the rule fixed before recording: the pot ends touching the plate (or within 2 cm of it). The user
  annotated it in the Policy tab's form, whose fields are still the sausage task's ("success" is the one used).
- **Light:** daytime; the 9 annotated runs say "no sun" (132603 was not annotated).
- **No count was predicted.** Offline, push was the hardest of the four tasks: its held-out error was 0.85 of holding
  the last command, against 0.62–0.67 for the other tasks' single-task models.

## 2. The runs

Run time from the run's start. Demo time is the recording's length.

| Run | Scene | Run time (demo) | End | Pushed to the plate | What happened, from the logs and frames |
|---|---|---|---|---|---|
| 132443 | 5 | 30.6 s (14.3) | stopped | **✗** | reached the pot's side away from the plate by 4 s, as the demo does, then hovered around the pot without pushing it toward the plate until stopped |
| 132603 | 16 | 11.8 s (16.1) | **fault** | **✗** | pushed the pot most of the way along the demo's route, leaving a gap to the plate of about half the pot's width (by eye); then the gripper came down over the pot and J2 lagged its command by 0.193 rad (limit 0.15): fault. Not annotated |
| 132656 | 27 | 13.1 s (11.1) | home | ✓ | pot pushed against the plate, arm back home |
| 132755 | 38 | 15.6 s (11.9) | **fault** | **✗** | pushed along the demo's route to about a quarter of the pot's width from the plate, started home, came back to the pot; J2 lagged by 0.162 rad: fault |
| 132852 | 60 | 10.0 s (9.6) | home | ✓ | close to the demo's path throughout (median 4 mm off it) |
| 132938 | 71 | 28.6 s (15.8) | stopped | **✗** | reached the pot by the base and moved it a little, then went away from it toward the table's middle and wandered there; the pot never neared the plate |
| 133041 | 82 | 12.4 s (12.2) | home | ✓ | pot pushed next to the plate, arm back home |
| 133214 | 93 | 15.5 s (16.4) | stopped | **✗** | the pot by the base: the arm reached down beside it and hovered there; never got behind it, so the pot did not move toward the plate |
| 133305 | 104 | 41.9 s (11.5) | stopped | **✗** | pushed along the demo's route to about a third of the pot's width from the plate by 12 s, then held the gripper over the pot for 30 s |
| 133436 | 115 | 23.2 s (13.1) | stopped | **✗** | pushed the pot partway, then the arm moved past it toward the plate and hovered; the pot stayed about one pot width short |

**Pushed to the plate in 3 of 10** (27, 60, 82). The 7 failures:
- **Stalled at the pot without pushing it to the plate:** 5, 93; 71 also left the pot and wandered.
- **Pushed toward the plate, stopped short, then hovered:** 104, 115.
- **Pushed most of the way, stopped short, then faulted on J2** with the gripper back at the pot: 16, 38.

None reached the 60 s limit: the user stopped the five hovering runs after 15–42 s. The three successes took about as
long as their demos (10.0–13.1 s against 9.6–12.2 s).

For reference, the other tasks' single-task models placed 9 of 10 (grape shift8, 30 Nov), 10 of 10 (carrot alone,
2 Dec) and 9 of 10 (sausage alone, 7 Dec) on their own held-out scenes.

## 3. The paths

`diag/push_paths.png` plots each run's end-effector path (x, y; the arm's reported pose) over its demo's
(`observation.eef` in the dataset), with the pot's start, its end in the demo and the plate (robot frame, from the
7 Dec dataset check's homography, ~1–2 cm). Table: median and 90th-percentile distance from the run's path to the
demo's; the share of the demo's pushing stretch (within 30 mm of its lowest point) that the run passed within 30 mm of.

| Scene | 5 | 16 | 27 | 38 | 60 | 71 | 82 | 93 | 104 | 115 |
|---|---|---|---|---|---|---|---|---|---|---|
| Outcome | ✗ | ✗ fault | ✓ | ✗ fault | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ |
| Run to demo path, median / p90 (mm) | 31 / 48 | 9 / 74 | 26 / 50 | 8 / 40 | 4 / 10 | 47 / 87 | 21 / 46 | 18 / 29 | 19 / 29 | 50 / 59 |
| Demo's push stretch covered | 0.49 | 0.21 | 0.84 | 0.82 | 1.00 | 0.19 | 0.82 | 0.09 | 0.90 | 0.25 |

- **The successes followed the demo's route** (median 4–26 mm off it, 82–100 % of the push stretch covered).
- **So did 38 and 104, which still failed:** both came within a few cm of the plate and stopped pushing.
- **5, 71, 93 and 115 left the route or never got behind the pot** (9–49 % of the push stretch covered).

## 4. Checks

- **Model, scene and settings, every run:** each run's meta has the checkpoint's sha256 (`caea737e…`), push's
  instruction, `task_override` null, `execute_k` 8, `blend_s` 0 and the held-out episode it was set up from. All
  match §1.
- **Scenes:** each run's first front frame blended with its demo's first frame (top row of each `diag/sheet_*.jpg`):
  the pot, plate and arm in place in all 10.
- **Outcomes:** the frames agree with the 9 annotations; 132603 (not annotated) ended with the pot short of the plate
  (`diag/r132603_end_zoom.jpg`). The gaps above are judged by eye in the front camera (`diag/ends_zoom.jpg`).
- **The gripper input was 0 in every request** (386 requests, 385 answered; one discarded when a run was stopped). So
  the risk raised offline did not occur: push alone's gripper stats have a spread of 0, so any non-zero reading would
  have been divided by 1e-6 (`runs/2026-12-08_piper_push_offline.md` §6). The policy's gripper output was 0 in every
  chunk.
- **Execution:** no inference failed. Latency p50 60.5 ms; one request over 100 ms (111.7, the first of the session).
  The limiter acted on 2.4–9.5 % of ticks (most in 38 and 93). Ends: back at the start pose (3), stopped from the
  Policy tab (5), J2 tracking fault (2).

## 5. What it shows, and what not

- **Shown:** push alone does not do the task on the arm: 3 of 10 held-out scenes, far below the 9–10 of 10 the other
  three tasks' single-task models reached on theirs. Offline, push was also the task furthest from its baseline.
- **Most failures pushed the pot toward the plate and stopped short:** in 4 of the 7 the pot was pushed toward the
  plate (16, 38 and 104 stopped a fraction of the pot's width short, 115 about one width short); 38 and 104 followed
  the demo's route closely. In 3 the arm never pushed the pot toward the plate (5, 93) or went elsewhere (71).
- **Not shown:**
  - why the push stops short. Neither the gripper input (0 throughout) nor the scenes (checked against the demos)
    explain it; light, one seed and one run per scene are not separated;
  - whether the GPM model would do better on the arm: offline its held-out error was lower (0.0374 against 0.0433)
    but it was not run (§6);
  - the effect of the J2 faults: both came after the push had stopped short, so they do not change the count.

## 6. Decision and next

- **The user, after the session:** push alone is "super worse"; **no need to test push GPM**. The user moves on to
  another task.
- **Push is parked.** Left open: GPM `stage3.pt` on push, and on sausage, carrot and grape (forgetting after push,
  `runs/2026-12-08_piper_push_offline.md` §3–4).

## 7. Files

```
results/piper_rollouts/2026-12-08/
  1324…–1334…_rollout/   # push alone, one run per held-out scene (10)
  diag/
    push_paths.py, push_paths.json, push_paths.png   # §3: run vs demo end-effector paths, per-run measures
    push_sheets.py, sheet_<run>_ep<scene>.jpg        # §4: scene check (top row) and 8 front frames per run
    r132603_end_zoom.jpg, ends_zoom.jpg              # crops of the pot-to-plate gap (16; 38, 104, 115)
results/piper_serve/piper_push__shift8__single__piper__push_pot_trim2_ho10_336__seed0__final/requests.jsonl
```
