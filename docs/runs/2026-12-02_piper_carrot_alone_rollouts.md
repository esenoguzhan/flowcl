# Piper carrot alone on the arm (Wed 2 Dec): the carrot-only policy put the carrot in the pot on all 10 held-out scenes, first run per scene; three releases opened only partway (44–64 mm), and the carrot fell in anyway

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). This is the first half of the carrot comparison
in `runs/2026-12-01_piper_carrot_gpm.md` §7, step 2. The GPM half (`stage1.pt` on the same 10 scenes) has not run yet.
The user ran the arm; Claude checked the logs and the frames afterwards, not only the annotations.
- **Zero-shot:** replan 8 and blending off in every run (`execute_k` 8, `blend_s` 0). No robot-side action changes.
- **Code:** flowcl `642f939` on `piper-table2` (the checkpoint is unchanged since the queue); PiperStudio `0fbe50b`,
  clean (`dirty: false` in every run's meta).
- **Logs:** `results/piper_rollouts/2026-12-02/` (copied from `~/piper_rollouts/2026-12-02`), runs 164444–170054.
  The checks are in its `diag/`, listed in §7.

## 1. The session, as set before the runs

Proposed in this conversation before any run; the user changed only the order.

- **Policy:** carrot alone, `results/piper_carrot/shift8/single__piper__carrot_pot_trim2_ho10_336__seed0/checkpoints/final.pt`
  (`2ce05e1d26b98877…`): 103 carrot demos, the shift8 recipe, 36,200 steps.
- **Initial conditions:** carrot's 10 held-out episodes (5, 16, 27, 38, 49, 60, 71, 82, 93, 104; every 11th from 5),
  fixed before training on 30 Nov. Each was set up from the recorded first frame shown on the Policy tab.
- **Order:** the plan in this conversation alternated carrot alone and GPM within each scene. **The user chose to run all
  ten with carrot alone first, then GPM on the same ten.** So any drift over the session (scene resets, light, the arm)
  falls on GPM only.
- **Counting:** one run per model per scene; the first run on each scene counts, and repeats are reported, not counted.
  **Placed** = the carrot released inside the pot and still there when the arm is back home.
- **Prediction, written first:** GPM within 2 scenes of carrot alone. Scene 82 flagged in advance: offline, carrot
  alone's release recall there was 0.00 (GPM 0.50).
- **Light:** the demos were recorded 30 Nov 18:04–19:29 under the lamps. The user reported the same light; the runs went
  16:44–17:01, each annotated "no sun".

## 2. What ran

| Run | Logged | Scene by image (§3) | Grasp: close at, height, held | Release: widest opening, height | Run | Outcome | Annotation |
|---|---|---|---|---|---|---|---|
| 164444 | ep 5 | ep 5 (5 px) | 5.5 s, z 99, 38 mm | **44 mm** (slid out), z 174 | 16.4 s | **placed** | placed |
| 164634 | ep 16 | ep 16 (4 px) | 5.1 s, z 106, 41 mm | 99 mm, z 178 | 13.8 s | **placed** | placed |
| 164927 | ep 27 | ep 27 (5 px) | 5.9 s, z 100, 39 mm | 99 mm, z 180 | 15.9 s | **placed** | placed |
| 165158 | ep 38 | ep 38 (4 px) | 4.9 s, z 101, 40 mm | 99 mm, z 182 | 15.0 s | **placed** | placed |
| 165314 | ep 49 | ep 49 (8 px) | 5.2 s, z 98, 36 mm | 99 mm, z 197 | 14.3 s | **placed** | placed |
| 165448 | ep 60 | ep 60 (carrot 1 px; pot by blend) | 6.2 s, z 104, 40 mm | **63 mm**, z 176 | 16.1 s | **placed** | placed |
| 165644 | ep 71 | ep 71 (carrot 4 px; pot by blend) | 6.3 s, z 106, 40 mm | **64 mm**, z 179 | 15.9 s | **placed** | placed |
| 165811 | ep 82 | ep 82 (4 px) | 6.7 s, z 100, 40 mm | 99 mm, z 173 | 17.5 s | **placed** | placed |
| 165927 | ep 93 | ep 93 (6 px) | 8.0 s, z 97, 40 mm | 99 mm, z 185 | 18.8 s | **placed** | placed |
| 170054 | ep 104 | ep 104 (carrot 1 px; pot rotated) | 4.7 s, z 101, 39 mm | 98 mm, z 184 | 18.8 s | **placed** | placed |

**10 of 10 placed**, first run per scene, no repeats. Every run ended "back at the start pose" (kind `complete`).
Heights are the gripper's z in mm, times from the run's start; the run time includes the return to the start pose.

## 3. Checks

- **Outcomes, from the logs and frames:**
  - Every run closed once, on the carrot. Close height 97–106 mm against the demos' 98–107 (p5–p95 of 114). Held
    width 36–41 mm against 39–41 (`outcomes.json`).
  - The wrist frames before each release show the carrot over the pot's opening (`strips_*.jpg`).
  - **The last front frame, cropped at the pot, shows the carrot lying inside it in all 10** (`end_pot_crops.jpg`).
  - The annotations agree in all 10. The form still has the F1 sausage fields (`sausage_in_pot`, `lid_on_pot`): the lid
    tick means nothing here, and its "success" was read with the frames.
- **Scenes, by image** (`scenes_carrot.py`, `scenes.json`):
  - **Method:** the carrot is the largest orange blob. The pot is the largest object left against the median of all
    114 demos' frame 0. A scene matches the demo whose carrot and pot centres are nearest, summed.
  - **Seven match their logged episode within 3.6–7.8 px.** The next-nearest demo is 39–86 px away, and it is always a
    training demo.
  - **60, 71 and 104 are their logged scenes too, but the pot measure was off for them.** The carrot is within 1–4 px,
    while the pot reads 17–31 px off. On 71 the sum even puts training episode 63 (32 px) ahead of 71 (35 px). Blending
    each first frame with the demo's frame 0 shows the pots coincide (`scene_blends.jpg`):
    - on 60 and 71 the pot stands next to the gripper. The rollout starts from the policy's start pose, not the
      demo's, and the arm's difference merges into the pot's blob;
    - on 104 the pot is rotated (its handles), not moved.
  - **Weaker than grape's colour check.** The steel pot has no colour of its own, so a pot next to the arm needs the
    eye.
- **Light** (`scenes.json`, the whole visible table in each run's first frame):

  | | demos (min–max, 114) | rollouts (min–max, 10) |
  |---|---|---|
  | mean grey | 147.7–157.0 | 150.1–156.7 |
  | sharp-edge share | 0.003–0.015 | 0.005–0.015 |
  | ramp residual | 0.052–0.072 | 0.051–0.060 |

- **Execution:**
  - No inference failed. Two requests (in 165448 and 170054) were in flight when the run ended and were discarded,
    as designed.
  - Latency p50 58.9–61.9 ms, max 113 ms (164444; ≤ 80 ms in the others).
  - The limiter acted on 7.8–13.2 % of ticks (grape gate: 3.6–13.5 %).
  - No tracking-error trip and no tick below the floor.
- **Cycle:** start to next start, median 94 s, max 173 s (between 16 and 27).

## 4. The releases

- **Seven of ten opened fully,** to 98–99 mm, over the pot at z 173–197.
- **On 5, 60 and 71 the command wavered for 1–2 s.** Instead of opening once, it went between shut and 35–70 mm:
  - **5:** the gripper never opened past 44 mm. With the command at 35 mm the measured width went 38 → 32 → 3 mm:
    the carrot slid out as the squeeze eased.
  - **60 and 71:** opened to 63–64 mm, closed, opened again, then shut.
  - In all three the gripper was already over the pot at z 174–179, so the carrot fell in.
- **The demos never do this.** The widest opening after the hold is 83.9 mm at the least, over all 114 (p5 99 mm), so
  the partial openings are the policy's own, not copied from the data.
- **Grape's release weakness is the same kind** (`runs/2026-11-30_piper_f1_gate.md`: on 69 shift8 carried the grape
  to the plate and never released; its second try twitched 12–18 mm for 18 s before releasing). Here it cost nothing,
  because the carrot drops from any partial opening over a deep pot.
- **Scene 82's offline flag did not show on the arm.** The relight check gave carrot alone a release recall of 0.00
  there; on the arm it opened to 99 mm and placed.

## 5. What it shows, and what not

- **On this task the recipe transfers to unseen layouts on the arm:** the carrot-only policy, trained on 103 demos,
  placed on all 10 held-out scenes at the first try, in 14–19 s each.
- **It sets the ceiling for the comparison.** GPM can match carrot alone or fall below it; it cannot do better on
  these scenes.
- **Not shown:**
  - GPM on carrot (next);
  - sun or stripes, more than one run per scene, a second seed;
  - how far the held-out scenes are from the training layouts in mm (39–86 px on the summed image measure, for the
    seven scenes where it is clean);
  - whether the policy reads the instruction: it is a single-task model.
- **The order is blocked** (§1), not alternated.

## 6. Next

1. **GPM `stage1.pt` on the same 10 scenes,** same order and settings. Pick it on the Policy tab: its own task is
   carrot, so no `--task` is needed. Check the scene picker after the switch, since it jumps back to the first held-out
   episode. Watch the releases.
2. Then the grape retention test and the same-scene instruction test (`runs/2026-12-01_piper_carrot_gpm.md` §7), to be
   planned.

## 7. Files

```
results/piper_rollouts/2026-12-02/
  1644…–1700…_rollout/                 # meta.json, ticks.npz, inferences.jsonl, frames/ (one front + wrist per inference)
  diag/
    phases.json, outcomes.json         # scripts/hw/piper_session_diag.py phases / outcomes (--source ~/piper_datasets/carrot_pot)
    strips.py, strips_0..4.jpg         # per run: start, grasp, before and after the release, end; front over wrist
    releases.json                      # from strips.py: grasp time, release time and position, widest opening
    scenes_carrot.py, scenes.json      # scene match, light, carrot at the end against the pot's box
    end_pot_crops.jpg                  # the last front frame of each run, cropped at the pot
    loose_scenes.jpg, scene_blends.jpg # 60, 71, 104 against their demos (and 38 as a reference in the blends)
```
