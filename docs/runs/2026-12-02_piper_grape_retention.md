# Piper grape retention on the arm (Wed 2 Dec): after learning carrot under GPM, the F1 grape model placed the grape on 8 of its 10 held-out scenes (9 of 10 before carrot, on 30 Nov); it reached and grasped as before, but waited at the plate before opening, never opened on two scenes, and released 11–21 mm higher on every scene both versions released

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). This is step 1 of the arm session in
`runs/2026-12-01_piper_carrot_gpm.md` §7: grape retention after carrot. Step 2 (carrot) is
`runs/2026-12-02_piper_carrot_rollouts.md`; step 3 (the same-scene instruction test) has not run. The user ran the arm,
and observed that some placements were slow, with a wait before the grape was put down. Claude checked the logs and
the frames afterwards, not only the annotations.
- **Zero-shot:** replan 8 and blending off in every run (`execute_k` 8, `blend_s` 0). No robot-side action changes.
- **Code:** flowcl `piper-table2` (serving code as at `642f939`; later commits are records); PiperStudio `0fbe50b`,
  clean (`dirty: false` in every run's meta).
- **Logs:** `results/piper_rollouts/2026-12-02/` (copied from `~/piper_rollouts/2026-12-02`), runs 174154–175357.
  The checks are in its `diag/gpm_grape/` (§8). The reference runs are in `results/piper_rollouts/2026-11-30/`.

## 1. The session, as set before the runs

- **Policy:** GPM `results/piper_cl/piper_grape_carrot__gpm_projected_adam_e99__seed0/checkpoints/stage1.pt`
  (`61737b22e00b586e…`): the F1 grape model, then 36,200 carrot steps under GPM e99.
  - **Served by hand, since the Policy tab cannot pass `--task`:** `scripts/hw/serve_piper.py --checkpoint … --task
    new_grape_plus_trim2_ho10_336 --port 8765`, in tmux `gpm_grape`. Its console log is
    `results/piper_serve/piper_cl__piper_grape_carrot__gpm_projected_adam_e99__seed0__stage1__grape.console.log`.
  - **PiperStudio was reconnected by hand.** It notices a new model only by the checkpoint's sha256, which serving
    grape does not change, so it would have kept carrot's metadata. The tab's tally was reset.
  - **Every run's meta records** the override (`checkpoint_task` carrot, `served_task` grape), grape's instruction,
    and grape's start pose. Both are the ones shift8 ran with on 30 Nov.
- **Reference: shift8 before carrot.** `results/piper_weekend/plus45_shift8/single__piper__new_grape_plus_trim2_ho10_336__seed0`,
  `final.pt` (`8d57cfa56a38ae46…`), which is GPM's stage 0 bitwise. Its first run per scene on 30 Nov
  (`runs/2026-11-30_piper_weekend_rollouts.md`, `runs/2026-11-30_piper_f1_gate.md`): 153550 (3), 164519 (7), 154240 (16),
  164829 (23), 154905 (28), 155506 (34), 160000 (64), 165022 (69), 160610 (70), 170042 (73). **9 of 10 placed.**
  - **The user chose to run GPM only.** shift8 did not run again today, so the comparison is across days, not
    alternated.
- **Initial conditions:** new_grape's 10 held-out episodes (3, 7, 16, 23, 28, 34, 64, 69, 70, 73), fixed on 24 Nov
  before training. Neither model trained on them (checked in the cache: they are its last 10 episodes, and both runs
  read the first 114). Each was set up from the recorded first frame on the Policy tab.
  - **They are not fresh:** they chose shift8 (the weekend rule) and ran on the arm twice before, so shift8's 9 of 10
    on them may be optimistic.
- **Counting:** one run per scene, and the first run counts. **Placed** = the grape released on the plate and still on
  it when the arm stops.
- **Prediction, written first:** GPM places at least 7 of 10 (within 2 of shift8).
  - **What to watch:** the first reach on 7, 16, 23 and 28, where offline the relit plausible reach fell; and the
    releases (shift8 held on 69; GPM held the carrot on 27 today).
- **Light:** under the room lamps after dark, 17:41–17:54, like the gate's second session (30 Nov 16:45–17:01). The
  first six shift8 runs were 15:33–16:08. Every run is annotated "no sun".

## 2. What ran

Heights are the gripper's z in mm, times from the run's start (§3 gives the measures).

| Run | Scene (grape and plate, px) | Grasp: close at, height, held | Release: fingers open at, wait at the spot, height | Run | Outcome | Annotation |
|---|---|---|---|---|---|---|
| 174154 | ep 3 (6) | 5.0 s, z 99, 49 mm | 17.7 s, **wait 10.0 s**, z 137 | 23.1 s | **placed** | placed |
| 174256 | ep 7 (3) | 4.6 s, z 100, 49 mm | **46.1 s, wait 37.7 s**, z 130 | 54.5 s | **placed** | placed |
| 174431 | ep 16 (2) | 5.2 s, z 102, 50 mm | 15.8 s, wait 7.6 s, z 129 | 20.9 s | **placed** | placed |
| 174539 | ep 23 (3) | 5.4 s, z 103, 51 mm | **never:** held over the plate's centre for 51 s, z 132–173 | 60.0 s (limit) | **not placed** | lifted, not placed |
| 174727 | ep 28 (4) | 5.2 s, z 101, 43 mm | 11.8 s, wait 3.5 s, z 126 | 17.3 s | **placed** | placed |
| 174834 | ep 34 (3) | 5.5 s, z 101, 51 mm | 26.3 s, **wait 17.9 s**, z 126 | 31.9 s | **placed** | placed |
| 174947 | ep 64 (2) | 5.2 s, z 99, 50 mm | 13.6 s, wait 6.4 s, z 124 | 17.8 s | **placed** | placed |
| 175106 | ep 69 (3) | 5.8 s, z 103, **72 mm** (sideways) | 12.8 s, wait 3.0 s, z 152 | 14.5 s (first-jump stop) | **placed** | placed, "couldn't return home" |
| 175216 | ep 70 (4) | 4.7 s, z 101, 50 mm | **never:** held at the plate's edge for 52 s, z 113–191, 737 mm of wandering | 60.0 s (limit) | **not placed** | lifted, not placed |
| 175357 | ep 73 (5) | 6.7 s, z 102, 50 mm | 15.5 s, wait 5.9 s, z 133 | 20.7 s | **placed** | placed |

**8 of 10 placed**, first run per scene, no repeats. That meets the prediction (≥ 7).

**Scene 69:**
- GPM closed across the bunch's length (72 mm held, against 43–51 mm on the other scenes).
- It released onto the plate at 12.8 s, 152 mm up, and the grape stayed there (the wrist frames at 13.4 and 14.4 s).
- At 14.5 s, lifting away, the next chunk's first J1 target was 0.158 rad from both the last command and the arm.
  PiperStudio's first-jump guard (limit 0.15 rad) stopped the run, and the arm stayed at (237, 84, 202) mm instead of
  returning home.
- That is a stop rule, not an action change, and it came after the release; the run counts as placed.

## 3. Before and after carrot

The measures, the same for rollouts and demos (`release_wait.py`):
- **grasp:** the close; **held:** the width 1–2 s after it;
- **release:** the first tick, after grasp + 1 s, where the measured width exceeds held + 10 mm;
- **arrive:** the first tick after the grasp where the gripper's x, y is within 20 mm of its x, y at the release;
- **carry** = arrive − grasp; **wait** = release − arrive. A run that never releases waits from arriving within
  20 mm of its final x, y to the end.

| Scene | Demo of the scene: carry, wait, release z | shift8, 30 Nov: carry, wait, release at, z | GPM, 2 Dec: carry, wait, release at, z |
|---|---|---|---|
| 3 | 2.5 s, 2.3 s, z 109 | 3.3 s, 4.2 s, 12.8 s, z 116 | 2.7 s, **10.0 s**, 17.7 s, z 137 |
| 7 | (opened only 4 mm, see below) | 2.8 s, 4.6 s, 12.3 s, z 115 | 3.8 s, **37.7 s**, 46.1 s, z 130 |
| 16 | 1.7 s, 3.1 s, z 112 | 2.7 s, 5.8 s, 14.0 s, z 114 | 3.0 s, 7.6 s, 15.8 s, z 129 |
| 23 | 3.1 s, 2.1 s, z 126 | 3.3 s, **18.1 s**, 27.3 s, z 112 | 3.2 s, **51.4 s, never** |
| 28 | 2.5 s, 2.5 s, z 125 | 2.4 s, 4.9 s, 13.2 s, z 115 | 3.2 s, 3.5 s, 11.8 s, z 126 |
| 34 | 2.0 s, 3.3 s, z 115 | 4.0 s, 2.9 s, 12.9 s, z 106 | 2.8 s, **17.9 s**, 26.3 s, z 126 |
| 64 | 1.8 s, 3.1 s, z 112 | 1.8 s, 4.1 s, 11.5 s, z 113 | 1.9 s, 6.4 s, 13.6 s, z 124 |
| 69 | 4.4 s, 3.3 s, z 112 | 3.0 s, **48.9 s, never** | 4.0 s, 3.0 s, 12.8 s, z 152 |
| 70 | 2.2 s, 3.7 s, z 116 | 5.3 s, 4.7 s, 15.0 s, z 108 | 3.5 s, **51.8 s, never** |
| 73 | 6.8 s, 2.1 s, z 116 | 3.5 s, 2.5 s, 12.1 s, z 119 | 2.9 s, 5.9 s, 15.5 s, z 133 |

All 88 new_grape demos whose release the measure finds: carry 1.7–5.0 s (p5–p95), **wait 1.1–4.5 s** (p50 2.5),
release z 99–143 mm (p50 115, p95 130). Demo 7 is the exception: there the operator loosened the grip only from 51 to
55 mm at about 12.4 s, and the grape dropped. The 10 mm rule misses that.

- **Placed: 9 of 10 before carrot, 8 of 10 after.** Three scenes disagree: 23 and 70 (GPM held), 69 (shift8 held).
  With one run per scene that is no evidence of a loss.
- **The reach and the grasp did not change.**
  - GPM closed at z 99–104 holding 43–51 mm (69: 72 mm, sideways), against shift8's 99–104 (73: 113) and 44–53 mm.
  - It reached the release spot 1.9–4.0 s after the grasp; shift8 took 1.8–5.3 s, the demos 1.7–5.0 s.
  - The four scenes flagged offline for the reach (7, 16, 23, 28) reached and grasped normally. 7 and 23 went wrong at
    the release instead.
- **The wait at the plate grew. This is the user's observation.**
  - GPM waited longer than shift8 on 8 of 10 scenes, and longer than any demo (4.5 s) on 8 of 10.
  - It waited 10 s or more on 5 scenes: 3, 7 and 34, then placed; 23 and 70, never released. shift8 did so on 2
    (23, then placed; 69, never).
  - During the long waits the arm hovered low over the plate rather than wandering: on 7, 38 s within 48 mm of x-y
    path at z 127–144. The exception is 70, with 737 mm of path around the plate's edge.
- **The release moved up, the most consistent change.**
  - On all 7 scenes where both released, GPM opened higher than shift8, by 11–21 mm: z 124–152 (median 129.5) against
    106–119 (median 114). Sign test 7 of 7, p = 0.016 two-sided.
  - The grasp heights are unchanged, so this is not an offset between the days.
  - Three of GPM's eight releases are above the demos' p95 (130 mm): 3 (137), 69 (152), 73 (133).
  - For comparison, the carrot releases were at z 173–197, over a deep pot.
- **Run time:** GPM's placements took until 11.8–46.1 s (median 15.6) to open, against shift8's 11.5–27.3 s (median
  12.9) and the demos' 8.9–15.3 s on these scenes.

## 4. Checks

- **Outcomes, from the logs and frames:** every run closed once on the grape. The strips (`gpm_grape/strips_*.jpg`)
  show it on the plate after the release in all 8 placed runs, and still in the fingers over the plate (23) or at its
  edge (70) at 60 s. **The annotations agree in all 10.** The form's fields are the sausage ones: "in pot" marks lifted
  and "lid on pot" marks on the plate, as on 30 Nov; on 69 the note records the stop.
- **Scenes** (`piper_session_diag.py scenes`, `gpm_grape/scenes.json`): grape and plate by colour, so the steel-pot
  problem of the carrot record does not arise. All 10 match their logged episode within 1.7–6.1 px (both objects
  summed); the next-nearest demo is 22–70 px away.
- **Light** (`gpm_grape/scenes.json`, the whole visible table in each first frame):

  | | demos (min–max, 90) | GPM, 2 Dec (min–max, 10) |
  |---|---|---|
  | mean grey | 148.3–157.1 | 151.1–158.8 |
  | sharp-edge share | 0.000–0.001 | 0.001 |
  | ramp residual | 0.045–0.052 | 0.045–0.050 |

  Two runs, 69 and 73, are 1–2 grey levels brighter than the brightest demo. On 30 Nov shift8's runs read 150–158,
  0.001 and 0.045–0.052, so the light was alike on both days.
- **Execution:**
  - No inference failed. One request in flight when 70 hit the time limit was discarded, as designed.
  - Latency p50 59.2–61.2 ms; max 112 ms (174154), ≤ 74 ms in the others.
  - The limiter acted on 5.2–14.3 % of ticks (30 Nov, both sessions: 3.1–13.5 %).
  - No tracking-error trip and no tick below the floor. One first-jump guard stop (69, after the release).
- **Cycle, start to next start:** median 73 s, max 108 s.

## 5. Readings

- **The holds are one failure across tasks and models:** the object carried to the target and never let go. shift8
  on grape 69 (30 Nov), GPM on carrot 27 and on grape 23 and 70 (today). No demo ends with the object still held.
- **The offline checks did not see the release change.**
  - Grape's release recall stayed at 0.97 → 1.00 after carrot, and the held-out joint error barely moved
    (0.0278 → 0.0296 rad).
  - The relight check's one warning, the reach, did not show on the arm.
  - Hesitation is closed-loop: an open-loop check on recorded frames cannot see the policy waiting over the plate.
- **A possible reading, not shown:** carrot's release, higher and over a pot, pulls grape's release up and makes it
  less decisive.
  - Against it: the shift is 11–21 mm, far from carrot's 173–197.
  - It is not separated from the day (30 Nov against 2 Dec) or from chance (one run per scene, one seed).
  - Without seq_ft on the same data, it cannot be put down to GPM either.

## 6. What it shows, and what not

- **Shown:**
  - After 36,200 carrot steps under GPM, the F1 grape model still reaches, grasps and carries the grape to the plate
    on all 10 held-out scenes. It placed 8 of 10 (9 before), within the prediction.
  - What changed is the release: later, with long waits on half the scenes, and 11–21 mm higher on every scene both
    versions released.
- **Not shown:**
  - that GPM caused the retention: there is no seq_ft contrast;
  - that carrot caused the release change: other day, one run per scene, one seed;
  - whether the policy reads the instruction (step 3);
  - sun or stripes.
- **The scenes are reused** (§1), which favours shift8 if anything.

## 7. Next

1. **The same-scene instruction test** (`runs/2026-12-01_piper_carrot_gpm.md` §7, step 3), to be planned: both objects
   and both targets in view, one start pose, each instruction given to `stage1.pt`.
2. **If the release change matters for the thesis:** shift8 and GPM alternated on the same day, to separate the day
   from the model; and a seq_ft run on the same data, to see whether GPM protects grape's release at all.

## 8. Files

```
results/piper_rollouts/2026-12-02/
  1741…–1753…_rollout/                 # GPM on grape: meta.json (task_override), ticks.npz, inferences.jsonl, frames/
  diag/gpm_grape/
    phases.json, outcomes.json         # scripts/hw/piper_session_diag.py phases / outcomes (--source ~/piper_datasets/new_grape)
    scenes.json, light.jpg, light_region.jpg   # piper_session_diag.py scenes: grape and plate, light
    strips_0..4.jpg, releases.json     # diag/strips.py: start, grasp, before and after the release, end
    release_wait.json                  # diag/release_wait.py: carry, wait and release height for GPM, shift8 (30 Nov) and demos
results/piper_serve/piper_cl__piper_grape_carrot__gpm_projected_adam_e99__seed0__stage1__grape*   # the hand-started server's log
```
Each set was analysed on a folder of symlinks to its own runs (the day holds three sets). `release_wait.py` keeps only
`new_grape` scenes: a first version also took GPM's carrot run on carrot scene 16 for grape scene 16.
