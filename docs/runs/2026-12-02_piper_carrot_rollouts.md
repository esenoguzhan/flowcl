# Piper carrot on the arm (Wed 2 Dec): carrot alone put the carrot in the pot on all 10 held-out scenes, GPM (grape, then carrot) on 9; GPM's miss on 27 carried the carrot to the pot and never released it

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). This is step 2 of the arm session in
`runs/2026-12-01_piper_carrot_gpm.md` §7: GPM `stage1.pt` against carrot alone on carrot's 10 held-out scenes. The
grape retention test and the same-scene instruction test (steps 1 and 3) have not run yet. The user ran the arm;
Claude checked the logs and the frames afterwards, not only the annotations.
- **Zero-shot:** replan 8 and blending off in every run (`execute_k` 8, `blend_s` 0). No robot-side action changes.
- **Code:** flowcl `642f939` on `piper-table2` (both checkpoints unchanged since the queue); PiperStudio `0fbe50b`,
  clean (`dirty: false` in every run's meta).
- **Logs:** `results/piper_rollouts/2026-12-02/` (copied from `~/piper_rollouts/2026-12-02`). Carrot alone
  164444–170054, GPM 171421–172821. The checks are in its `diag/` (carrot alone, and the scene check of both) and
  `diag/gpm/`, listed in §8.
- **Revised:** a first version (`8f9309c`, carrot alone only) put three pot offsets down to the arm's start pose and a
  rotated pot. That was wrong; §4 has the corrected scene check.

## 1. The session, as set before the runs

Proposed in this conversation before any run; the user changed only the order.

| | **Carrot alone** | **GPM** |
|---|---|---|
| Checkpoint | `results/piper_carrot/shift8/single__piper__carrot_pot_trim2_ho10_336__seed0/checkpoints/final.pt` | `results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0/checkpoints/stage1.pt` |
| sha256 | `2ce05e1d26b98877…` | `61737b22e00b586e…` |
| Trained on | 103 carrot demos | the F1 grape model (114 grape demos), then the same 103 carrot demos under GPM e99 |
| Served as | carrot, its own task | carrot, its own task (no `--task` override); the same start pose |

- **Initial conditions:** carrot's 10 held-out episodes (5, 16, 27, 38, 49, 60, 71, 82, 93, 104; every 11th from 5),
  fixed before training on 30 Nov. Each was set up from the recorded first frame shown on the Policy tab.
- **Order:** the plan alternated the two models within each scene. **The user chose to run all ten with carrot alone
  first (16:44–17:01), then GPM on the same ten (17:14–17:30).** So any drift over the session (scene resets, light,
  the arm) falls on GPM only.
- **Counting:** one run per model per scene; the first run on each scene counts, and repeats are reported, not counted.
  **Placed** = the carrot released inside the pot and still there when the arm is back home.
- **Prediction, written first:** GPM within 2 scenes of carrot alone. Scene 82 flagged in advance: offline, carrot
  alone's release recall there was 0.00 (GPM 0.50).
- **Light:** the demos were recorded 30 Nov 18:04–19:29 under the lamps. The user reported the same light; every run
  is annotated "no sun".

## 2. What ran

Heights are the gripper's z in mm, times from the run's start. The run time includes the return to the start pose.
"Scene" is the carrot's distance from the logged demo's and the pot's shift by template (§4).

**Carrot alone, 16:44–17:01**

| Run | Logged | Scene: carrot, pot | Grasp: close at, height, held | Release: widest opening, height | Run | Outcome | Annotation |
|---|---|---|---|---|---|---|---|
| 164444 | ep 5 | 0.9 px, (−1, −4) | 5.5 s, z 99, 38 mm | **44 mm** (slid out), z 174 | 16.4 s | **placed** | placed |
| 164634 | ep 16 | 3.3 px, (+1, +1) | 5.1 s, z 106, 41 mm | 99 mm, z 178 | 13.8 s | **placed** | placed |
| 164927 | ep 27 | 2.1 px, (−1, −2) | 5.9 s, z 100, 39 mm | 99 mm, z 180 | 15.9 s | **placed** | placed |
| 165158 | ep 38 | 1.0 px, (−2, +2) | 4.9 s, z 101, 40 mm | 99 mm, z 182 | 15.0 s | **placed** | placed |
| 165314 | ep 49 | 5.9 px, (−2, −1) | 5.2 s, z 98, 36 mm | 99 mm, z 197 | 14.3 s | **placed** | placed |
| 165448 | ep 60 | 1.1 px, (+2, 0) | 6.2 s, z 104, 40 mm | **63 mm**, z 176 | 16.1 s | **placed** | placed |
| 165644 | ep 71 | 3.5 px, (+2, 0) | 6.3 s, z 106, 40 mm | **64 mm**, z 179 | 15.9 s | **placed** | placed |
| 165811 | ep 82 | 1.7 px, (−1, −2) | 6.7 s, z 100, 40 mm | 99 mm, z 173 | 17.5 s | **placed** | placed |
| 165927 | ep 93 | 3.0 px, (0, +1) | 8.0 s, z 97, 40 mm | 99 mm, z 185 | 18.8 s | **placed** | placed |
| 170054 | ep 104 | 0.7 px, (−3, +3) | 4.7 s, z 101, 39 mm | 98 mm, z 184 | 18.8 s | **placed** | placed |

**GPM, 17:14–17:30**

| Run | Logged | Scene: carrot, pot | Grasp: close at, height, held | Release: widest opening, height | Run | Outcome | Annotation |
|---|---|---|---|---|---|---|---|
| 171421 | ep 5 | 4.5 px, (−1, 0) | 6.2 s, z 100, 40 mm | 99 mm, z 192 | 18.8 s | **placed** | placed |
| 171618 | ep 16 | 1.8 px, (0, 0) | 5.1 s, z 107, 40 mm | 99 mm, z 175 | 13.9 s | **placed** | placed |
| 171824 | ep 27 | 6.3 px, (−3, −2) | 6.3 s, z 104, 40 mm | **never opened**; held at z 173–182 over the pot | 60.0 s (limit) | **not placed** | in pot ticked, not success |
| 172109 | ep 38 | 4.0 px, (−2, +5) | 5.3 s, z 103, 40 mm | **48 mm**, z 174 | 15.4 s | **placed** | placed |
| 172217 | ep 49 | 3.1 px, (−2, −1) | 5.6 s, z 98, 40 mm | **68 mm**, z 176 | 13.8 s | **placed** | placed |
| 172331 | ep 60 | 3.6 px, (0, +2) | 6.1 s, z 102, 40 mm | 100 mm, z 186 | 15.4 s | **placed** | placed |
| 172439 | ep 71 | 1.7 px, (+2, −4) | 6.8 s, z 101, 40 mm | **45 mm**, z 179 | 16.6 s | **placed** | placed |
| 172552 | ep 82 | 1.6 px, (0, −2) | 6.3 s, z 102, 40 mm | 98 mm, z 180 | 17.4 s | **placed** | placed |
| 172713 | ep 93 | 2.5 px, (+3, 0) | 6.1 s, z 98, 40 mm | 99 mm, z 186 | 17.3 s | **placed** | placed |
| 172821 | ep 104 | 1.5 px, (−3, +5) | 4.9 s, z 103, 40 mm | 99 mm, z 188 | 16.5 s | **placed** | placed |

One run per model per scene, no repeats. Every run ended "back at the start pose" except GPM's 27 (time limit).

## 3. The comparison

| | Carrot alone | GPM |
|---|---|---|
| **Placed** (first run per scene) | **10 of 10** | **9 of 10** (27 not) |
| Release: fully open / partway / never | 7 / 3 / 0 | 6 / 3 / 1 |
| Grasp height, held width | z 97–106, 36–41 mm | z 98–107, 40 mm |
| Run time (placed runs) | 13.8–18.8 s | 13.8–18.8 s |

- **The two disagree on one scene (27). That is within the prediction (2 scenes).** With one run per scene, one
  discordant scene is no evidence that GPM does carrot worse.
- **Carrot alone sets the ceiling:** at 10 of 10, GPM could only match or fall below it on these scenes.
- **The partial releases fall on different scenes:** 5, 60 and 71 for carrot alone; 38, 49 and 71 for GPM. Only 71 is
  shared.
- **Offline, GPM was level with or better than carrot alone on carrot** (held-out joint error 0.0271 against 0.0293 rad).
  On the arm the difference is one hold on 27.

## 4. Checks

- **Outcomes, from the logs and frames, for both sets:**
  - Every run closed once, on the carrot: close height 97–107 mm against the demos' 98–107 (p5–p95 of 114); held width
    36–41 mm against 39–41 (`outcomes.json`, `gpm/outcomes.json`).
  - The wrist frames before each release show the carrot over the pot's opening (`strips_*.jpg`, `gpm/strips_*.jpg`).
  - **The last front frame, cropped at the pot, shows the carrot lying inside it in 19 runs.** In GPM's 27 the carrot
    is still in the fingers, its tip inside the pot's rim (`end_pot_crops.jpg`, `gpm/end_pot_crops.jpg`).
  - **The annotations agree on the 19 placements and on 27's failure.** The form still has the F1 sausage fields
    (`sausage_in_pot`, `lid_on_pot`); the lid tick means nothing here. On 27 the user ticked "in pot" but not success;
    the frames show the carrot held at the rim, not released.
- **Scenes** (`pot_check.py`, `pot_check.json`):
  - **Every run was on its logged scene.** The carrot is within 0.7–6.3 px of the logged demo's, by its orange blob.
    The demo's pot, template-matched into the run's first frame, is within 5 px in x and y (correlation 0.89–0.98).
  - **How new the scenes are:** the nearest training demo by layout (carrot and pot distances summed) is 42–77 px
    away. Four of those pot matches are weak (correlation 0.57–0.78), so the figure is rough. The carrot alone is
    close to a training carrot: 1–28 px (scene 93's within 1 px of training episode 43's). How far that is in mm is
    not measured.
  - **Corrected:** the first version of this record matched scenes by a pot blob against the median table
    (`scenes_carrot.py`). That blob often catches only part of the steel pot (boxes 25–71 px wide, depending on reflections), so on
    60, 71 and 104 it read 17–31 px off. It put this down to the arm's start pose (60, 71) and a rotated pot (104).
    **That was wrong:** GPM started from the same pose, and its blob matched 60 and 71 within 6 px. The template
    check above shows the pot in place in all 20 runs.
- **Light** (`scenes.json`, `gpm/scenes.json`, the whole visible table in each run's first frame):

  | | demos (min–max, 114) | carrot alone (min–max, 10) | GPM (min–max, 10) |
  |---|---|---|---|
  | mean grey | 147.7–157.0 | 150.1–156.7 | 149.4–155.3 |
  | sharp-edge share | 0.003–0.015 | 0.005–0.015 | 0.007–0.015 |
  | ramp residual | 0.052–0.072 | 0.051–0.060 | 0.051–0.065 |

- **Execution:**
  - No inference failed in either set. Three requests (one each in 165448, 170054 and 171421) were in flight when the
    run ended and were discarded, as designed, and a fourth when 171824 hit the time limit.
  - Latency p50 58.8–62.3 ms; max 113 ms (164444) and 118 ms (171421), ≤ 80 ms in the others.
  - The limiter acted on 7.8–13.2 % of ticks for carrot alone and 4.3–10.3 % for GPM (grape gate: 3.6–13.5 %).
  - No tracking-error trip and no tick below the floor.
- **Cycle, start to next start:** carrot alone median 94 s, max 173 s; GPM median 74 s, max 165 s (after 27's 60 s).

## 5. The releases

- **Fully open (98–100 mm) over the pot at z 173–197:** 7 runs for carrot alone, 6 for GPM.
- **Partway:**
  - **carrot alone, 5, 60, 71:** the command went between shut and 35–70 mm for 1–2 s instead of opening once. On 5
    the gripper never opened past 44 mm: with the command at 35 mm the measured width went 38 → 32 → 3 mm, so the
    carrot slid out as the squeeze eased. On 60 and 71 it opened to 63–64 mm, closed, opened again, then shut;
  - **GPM, 38, 49, 71:** opened to 45–68 mm, briefly, then shut.

  In all six the gripper was already over the pot at z 174–179, so the carrot fell in.
- **Never (GPM, 27).** It grasped at 6.3 s and reached the pot by about 10 s, at (331, −105, 180) mm. It then stayed
  there, within 4 mm in x and y and 9 mm in z, until the 60 s limit. The gripper command never exceeded 9.3 mm (p99
  1.5 mm), and the measured width held at 39.9 mm. Carrot alone released from nearly the same spot, (351, −108, 180),
  at 12.0 s.
- **The demos never release partway:** the widest opening after the hold is 83.9 mm at the least, over all 114 (p5
  99 mm). So the partial openings, and the hold, are the policies' own.
- **Grape showed the same failure** (`runs/2026-11-30_piper_f1_gate.md`): on 69 shift8 carried the grape to the plate
  and never released, and its second try twitched 12–18 mm for 18 s before releasing. A hold at the target has now
  appeared under both kinds of model trained with the shift8 recipe (single-task grape; GPM on carrot). One case each
  does not say whether GPM makes it more likely.
- **The offline release check predicted neither case.** It flagged 82 for carrot alone (recall 0.00), which released
  fully on the arm. It gave GPM recall 1.00 on 27, the scene where GPM held.

## 6. What it shows, and what not

- **On carrot, both policies transfer to the held-out scenes on the arm,** first try, 14–19 s per placement: carrot
  alone on 10 of 10, GPM on 9 of 10.
- **Shown:** the GPM model, after learning grape and then carrot, still does carrot on the arm about as well as the
  carrot-only model, matching the offline result.
- **Not shown:**
  - a difference between the two: one discordant scene in ten;
  - grape retention on the arm (step 1, next);
  - whether the policy reads the instruction: in separate scenes the objects alone can pick the task (step 3);
  - sun or stripes, more than one run per scene, a second seed.
- **The order is blocked** (§1), not alternated: GPM ran second.
- **The weak point of both is the release:** partial in 6 of 20 runs and absent once. On a deep pot a partial
  release still counts as placed; on a flat target such as grape's plate it might not.

## 7. Next

1. **Grape retention (step 1):** shift8 `final.pt` and GPM `stage1.pt` on grape's 10 held-out layouts. GPM must be
   served by hand: `serve_piper.py --task new_grape_plus_trim2_ho10_336` (the Policy tab cannot pass `--task`). The
   plan, including whether shift8 runs again or 30 Nov's 9 of 10 stands as the reference, is still to be set. Watch
   the first reach on 7, 16, 23 and 28 (offline, the relit plausible reach fell there) and the releases.
2. **The same-scene instruction test (step 3)** after that.

## 8. Files

```
results/piper_rollouts/2026-12-02/
  1644…–1700…_rollout/                 # carrot alone: meta.json, ticks.npz, inferences.jsonl, frames/ (front + wrist per inference)
  1714…–1728…_rollout/                 # GPM
  diag/                                # carrot alone unless noted
    phases.json, outcomes.json         # scripts/hw/piper_session_diag.py phases / outcomes (--source ~/piper_datasets/carrot_pot)
    strips.py, strips_0..4.jpg         # per run: start, grasp, before and after the release, end; front over wrist
                                       # (strips.py takes an output folder; a run that never releases is drawn to its end)
    releases.json                      # from strips.py: grasp time, release time and position, widest opening
    scenes_carrot.py, scenes.json      # light, the carrot at the end against the pot's box; its pot blob is superseded
    end_pot_crops.jpg                  # the last front frame of each run, cropped at the pot
    loose_scenes.jpg, scene_blends.jpg # 60, 71, 104 against their demos (and 38 in the blends), from the first version
    pot_check.py, pot_check.json       # both sets: carrot distance, pot by template, nearest training layout
    gpm/                               # the same for GPM's runs: phases, outcomes, strips_0..4, releases, scenes, end_pot_crops
```
