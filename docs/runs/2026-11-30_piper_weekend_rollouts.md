# Piper second table, the weekend runs on the arm (Mon 30 Nov): on the six held-out scenes plus45_shift8 placed the grape in 6 of 6, B in 5 of 6 and plus45 in 4 of 6, all first try; one run per scene does not separate them

**Status: thesis plan F1, the paired arm test of the weekend queue** (`scripts/queue_piper_weekend.sh`; the queue's
results in `status.md`, the previous session `runs/2026-11-27_piper_held_out_rollouts.md`). The user ran the session;
Claude checked the logs and the recordings afterwards, without relying on the annotations alone.
- **Zero-shot:** every rollout replanned every 8 ticks with blending off (`execute_k` 8, `blend_s` 0 in every
  `meta.json`), so the commands are the policy's own.
- **Code:** flowcl `29e6c3f` on `piper-table2` (the same code as the queue's `abdb2e2`; only `status.md` changed),
  server `serve_piper.py`, live frames through the training video at crf 30. PiperStudio `0fbe50b` on
  `policy-picker-groups`, clean.
- **Analysis:** `scripts/hw/piper_session_diag.py` `scenes`, `outcomes` and `phases`, then the end-pose and gripper
  traces of the failed and slow runs, and each run's first and last front frame cropped around the grape and the plate.
  Outputs in `results/piper_rollouts/2026-11-30/diag/`: `front_strips_{0,1,2}.jpg` (start, close, wrist at the
  close, release, end; made by `diag/strips.py`), `end_crops_{0,1}.jpg`, `end_frames.json`, `light.jpg`.
- **Logs:** `results/piper_rollouts/2026-11-30/`, copied from `~/piper_rollouts/2026-11-30`: 18 rollouts and 1 probe,
  15:33–16:08.

## 1. The design

Fixed before the session (this conversation, 30 Nov about 15:25; the shortlist script's note fixed on 27 Nov that
Monday's paired trials against B are the placement test):
- **Three seed-0 policies, the same 10 new_grape episodes held out** (embodiment `agilex_piper_table2_336`, both
  trims, daylight 0.3, shadows 0.5 with maps 0.5):

  | | Run | Trained on | sha256 |
  |---|---|---|---|
  | **B** | `results/piper_shadow/b3_mix/single__piper__new_grape_trim2_ho10_336__seed0` | 80 demos, 30k steps (Friday's B) | `fee9471867ead720…` |
  | **shift8** | `results/piper_weekend/plus45_shift8/single__piper__new_grape_plus_trim2_ho10_336__seed0` | 114 demos (new_grape_2 added), 8 px shift | `8d57cfa56a38ae46…` |
  | **plus45** | `results/piper_weekend/plus45/single__piper__new_grape_plus_trim2_ho10_336__seed0` | 114 demos, no shift | `09c7e2621d3153b5…` |

  shift8 is the recipe the rule picked for the final fit (`plus_all`); plus45 is the recipe of the exploratory
  `plus_all_plain`. Neither final fit went on the arm: they trained on these scenes.
- **The six held-out scenes of Friday,** each set up from the recorded episode's first frame with PiperStudio's
  overlay: episodes 3, 16, 28, 34, 64, 70. One rollout per policy per scene.
- **Order reversed at each scene** (B shift8 plus45, then plus45 shift8 B, …), so the server switches twice per scene
  and never between scenes. The logs follow this order exactly.
- **Annotation** on the Policy tab's form: "sausage in the pot" = lifted, "lid on the pot" = the grape ended on the
  plate, the note = what happened and the light.

## 2. What was checked

**Scenes, by image.** `scenes` matches each rollout's first front frame to every demo's frame 0: all 18 match their
intended episode within 3–7 px (grape and plate together; the next-nearest episode 38–70 px away), and all 18 are
logged under the right episode. The scene picker reset of Friday did not cost any run: the user re-picked the episode
after each switch.

**Outcomes, from the logs and the frames, against the annotations.**
- 17 of 18 rollouts are annotated; each annotation agrees with the gripper trace and the last front frame.
- The unannotated one (#14, shift8 on episode 64, 16:00) placed: one close at z 99 holding 50.7 mm, an opening at
  (232, 54, 113) mm by the plate, and the grape on the plate in the last frame.
- B's episode 16 run is annotated placed with "grasp was not really good": the trace shows why (§4).
- On the plates by the base (64, 70) the arm at home hides part of the plate in the last frame, so a colour measure
  of the grape's share inside the plate's outline is unreliable there (0.09–0.21 on 70); the crops show the grape
  on the plate in all six of those runs.

**Light.** Every note says "no sun". The whole-table measures sit inside the demos' range in every run: mean grey
150–158 (demos 148–157), sharp-edge share 0.001 (demos 0.000–0.001), residual after a linear ramp 0.045–0.052 (demos
0.045–0.052). Friday's residual was 0.057–0.061, so today's light was closer to the demos'. No drift toward sunset
over the 35 min. The shadow augmentation was not tested.

**Execution.** No inference failed (the one discarded request in three runs is the one in flight when the run ended).
Latency p50 59–62 ms, max 118 ms; frame age max 67 ms; tick interval p50 5.0 ms, max 33 ms; the speed limiter clamped
3.1–12.5 % of ticks; no tick below the floor, no tracking fault, no control-loop stall in PiperStudio's log. One run
ended on the first-jump guard (#9, §4), a stop rule, not an action change. The probe at 15:31 failed its first-jump
check because the arm was not at the start pose; the rollouts moved it there first.

## 3. Results

Time = when the gripper opened over the plate; close = the height (mm) of the close and the width held.

| Episode | B | shift8 | plus45 |
|---|---|---|---|
| 3 | **placed** 9.9 s (close z 100, 52 mm) | **placed** 12.7 s (100, 44 mm) | **placed** 11.5 s (104, 56 mm) |
| 16 | **placed**, dropped: closed high (z 121) on 34.5 mm, the grape slipped out over the plate at 14.6–15.4 s, z 128 | **placed** 13.8 s (100, 47 mm) | slip: closed at z 110, held 0.5 s, lost it lifting; then 53 s shut, from 18 s parked at x 560–569, z 170–188 (time limit) |
| 28 | never closed on it: 50 s shut, x 227–527, never below z 136; opened at 50.6 s, down to z 125, never closed (time limit) | **placed** 12.0 s (102, 49 mm) | opened at z 157 for 1.1 s, closed at z 170 above the grape, 33 s shut over the plate; stopped by the J2 first-jump guard at 38 s |
| 34 | **placed** 10.4 s (101, 50 mm) | **placed** 12.6 s (100, 50 mm) | **placed** 12.0 s (98, 50 mm) |
| 64 | **placed** 11.6 s (107, 51 mm) | **placed** 11.1 s (99, 51 mm) | **placed** 10.4 s (100, 50 mm) |
| 70 | **placed** 11.4 s (106, 49 mm) | **placed** 14.9 s (104, 47 mm) | **placed** 23.3 s (105, 48 mm), after 13 s at the release spot, z 106–110 |
| **Placed** | **5 of 6** (all first try) | **6 of 6** (all first try) | **4 of 6** (all first try) |
| Lifted | 5 of 6 | 6 of 6 | 4 of 6 |
| Left home | 6 of 6 (0.3–0.5 s) | 6 of 6 (0.2–0.4 s) | 6 of 6 (0.2–0.4 s) |

Demo closes for comparison: z p50 102 mm (p95 116), held p50 50 mm.

## 4. The failures and the near misses

- **Every failure is a stall with the gripper shut on nothing, and no run retried.** B on 28 (50 s), plus45 on 16
  (53 s) and plus45 on 28 (33 s) close without the grape, then wander or hover with the command at 0 mm; only B on 28
  reopened, at 50.6 s, too late. This is Friday's "long stalls with the gripper shut" again.
- **Episode 28 (grape and plate 34 px apart, the closest pair).** B failed it on both days. shift8 grasped at
  (300, 12, 99); B's arm at 6 s was at (357, 2, 149), 57 mm farther out and 50 mm higher, and kept hunting along x
  with the gripper shut. plus45 behaved like B: one short opening at z 157, a close at z 170, then 33 s over the plate.
- **Grasp height.** The two weak grasps closed high: B on 16 at z 121 (held 34.5 mm, the grape by its top) and
  plus45 on 16 at z 110 (held 0.5 s, then slipped while lifting). shift8's six closes are at z 99–104, the demos'
  median band.
- **B's drop on 16.** Over the plate the commanded opening flickered 0–20 mm (`phases` calls an opening from 30 mm)
  and the loose grape fell from z 128; it landed tilted on the plate. Placed, but by a drop rather than a release.
- **plus45's dwell on 70.** It reached the release spot by the base at 10 s and held the grape there, z 106–110, for
  13 s before opening at 23.3 s. Friday's B held at the rim of the same plate for 48 s and never opened; today B
  opened 6 s after its grasp. The release measures of the relight check (recall 1.00 on 70 for all three) do not see this,
  as noted on 28 Nov: it is closed-loop.

## 5. Against Friday and the offline checks

- **B, the same checkpoint on the same scenes, placed 4 of 6 on Friday and 5 of 6 today.** The difference is 70 (rim
  hold Friday, released today); 28 failed both days. A one-run flip between days is as large as any difference
  between the policies today.
- **Offline, shift8 and plus45 looked alike and both beat B**, above all on 28 (relit approach MAE 0.013 and 0.012
  against B's 0.052). On the arm both B and plus45 failed 28 the same way, and shift8 placed it. The offline approach
  error predicted B's failure there but not plus45's.
- **The shortlist's one flag against shift8** (no on-time release in 22 % of scene 3's relit variants) did not show:
  in clean light shift8 released on 3 at 12.7 s. Relit variants were not on the arm.
- **The start checks** (all three leave home within 2 s in demo light) held: every run left home in 0.2–0.5 s.

## 6. What this shows, and what not

- **Ranking on the arm: shift8 6, B 5, plus45 4 of 6, all first try.** One run per scene: shift8 and B differ on one
  scene, shift8 and plus45 on two, all in shift8's favour; an exact two-sided sign test on two discordant pairs gives
  p = 0.5.
  The ranking is a lean, not a result. It does agree with the rule's pick (shift8's recipe is `plus_all`'s).
- **Adding new_grape_2 (39 targeted demos) did not by itself fix 28:** plus45 has them and failed it. Whether the
  8 px shift is what fixed it for shift8 is not shown by one run.
- **Not tested:** sun or stripes (the shadow augmentation), the final fits `plus_all` and `plus_all_plain`, scenes
  away from the recorded episodes.

## 7. Open

- Which final fit to deploy: the arm leans to shift8's recipe (`plus_all`), the offline checks did not separate them,
  and `plus_all` showed carry-time openings of 0.08–0.10 on its training scenes against 0.00–0.03 for `plus_all_plain`.
- More runs per scene (28, 16, 70 first) to separate the policies; the stall with the gripper shut and no retry is
  the failure left in all three.
