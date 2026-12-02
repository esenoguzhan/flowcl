# Piper release swap (Wed 2 Dec, offline): by the fixed rules the 2 Dec factor is not identified, since the matched gap is unresolved. Descriptively the wrist image carries what gap there is, and neither the state nor the image's global colour does.

**Status: exploratory, offline, no arm and no training.** This follows `runs/2026-12-02_piper_release_diag.md`. On
GPM's 2 Dec grape observations both models plan the opening past the executed ticks, while on shift8's 30 Nov
observations of the same scenes they open. This step asked which input of the 2 Dec observations does that.

The plan was reviewed by GPT, and the points that held were adopted:
- the single swap from DDD, tested against half the gap, is the primary measure;
- the removal direction is written out;
- the colour wording is "not explained by global colour", not "content";
- the replay gate is on native requests only;
- a gripper-width diagnostic and timing classes were added.

The readings were fixed before running.

- **Code:** `scripts/hw/piper_release_check.py swap`, `piper-table2` at `8d366ee`. Tests:
  `tests/test_piper_release_check.py` (23). The replay's selection is shared through `scene_requests` and is
  identical on all 20 runs (579 requests).
- **Run:** tmux `release_swap`, 22:06–23:40, `--unbatched`: one sample call per seed, as in the replay.
  - Batched sampling would have been 6× faster, but it departs by up to 7.6e-5 m on GPM. That is more than the
    gate's 1e-5 m borderline.
- **Models:** shift8 and GPM `stage1.pt` (grape by its task override), seeds 0–15.

## 1. Design

- **The policy's inputs:** the front image, the wrist image and the state (6 joints + gripper width), one frame,
  no history. A full factorial over the three partitions the day difference.
- **Primary set (add direction):** each 2 Dec post-entry holding request below 150 mm (335, in 9 scenes; 69 has
  none) paired with the nearest 30 Nov request of the same scene by end-effector x, y, z.
  - Median 20 mm apart (7–29 mm). The 30 Nov partner sits 0–14 mm lower.
  - j6 differs by 0.6 rad on 70 and 0.5 rad on 73.
- **Secondary set (removal direction):** 96 30 Nov anchors with the nearest 2 Dec request.
- **Cells:**
  - 8 factorial cells, labelled front, wrist, state by day (N = 30 Nov, D = 2 Dec);
  - the anchor's images recoloured to the partner's LAB mean and std (front, wrist, both);
  - the anchor's state with j6, the gripper width or j1–j5 from the partner.
- **Scoring:** "plans an executed opening" over the fixed executed interval (p 0.97–8.9), against the anchor's
  held + 10 mm.
- **Statistics:** scene means, scenes weighted equally. One bootstrap over scenes and seeds (4000), shared by all
  contrasts.
- **Replay gate: passed.** All 431 native requests, 13,792 samples: each seed's outcome under the request's own
  p range and threshold equals `release_replay.json`, with no mismatches and no borderline cases.

## 2. Readings (fixed before running)

| Set / model | Gap G = O(NNN) − O(DDD) | Reading |
|---|---|---|
| **Primary / GPM** | +0.210 [−0.030, +0.476] | **matched gap unresolved**: the factors are not read |
| Primary / shift8 | +0.068 [−0.054, +0.267] | matched gap unresolved |
| Secondary / GPM | +0.306 [+0.109, +0.459] | gap; see below |
| Secondary / shift8 | +0.086 [−0.146, +0.240] | matched gap unresolved |

**Secondary / GPM**, removal contrasts K = O(NNN) − O(the input from D):
- wrist +0.262 [+0.059, +0.447]: **restores some** (K − 0.5 G: +0.109 [−0.028, +0.243], not half);
- front +0.033 [−0.023, +0.092] and state +0.003 [−0.028, +0.036]: **no**;
- two factors: front + wrist +0.282 and wrist + state +0.239, both "restores some". None reaches half.
- **Headline: only the full observation.**
- **Colour:** the wrist's global colour, C +0.003 [−0.017, +0.026], is **not explained by global colour**.
- **State parts:** not read, since the state swap is not positive.

**By rule 8 the primary reading stands, so the 2 Dec factor is not identified.** The secondary set's gap and its
wrist effect are flagged as a disagreement with the unresolved primary.

## 3. Descriptive: why the primary gap is unresolved, and what carries it where it exists

**The gap sits in four scenes.** In the other five, the nearest 30 Nov observations hold too.

| Scene | pairs (partners) | median distance (mm) | median \|Δj6\| (rad) | GPM DDD | GPM NNN | G | R_wrist | R_front | R_state |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 15 (1) | 28.1 | 0.01 | 0.07 | 0.94 | +0.87 | +0.48 | +0.00 | +0.00 |
| 70 | 93 (6) | 20.0 | 0.63 | 0.00 | 0.72 | +0.72 | +0.45 | +0.00 | +0.00 |
| 73 | 7 (2) | 25.3 | 0.47 | 0.30 | 0.86 | +0.55 | +0.55 | +0.29 | −0.06 |
| 64 | 8 (2) | 10.0 | 0.12 | 0.20 | 0.38 | +0.18 | +0.19 | +0.06 | +0.14 |
| 7 | 71 (3) | 13.4 | 0.16 | 0.00 | 0.00 | −0.00 | −0.00 | +0.09 | +0.01 |
| 16 | 12 (2) | 20.9 | 0.20 | 0.11 | 0.00 | −0.11 | −0.11 | −0.02 | −0.03 |
| 23 | 90 (4) | 22.8 | 0.12 | 0.01 | 0.02 | +0.00 | −0.01 | +0.18 | −0.01 |
| 28 | 7 (4) | 6.6 | 0.18 | 0.29 | 0.00 | −0.29 | −0.24 | −0.19 | −0.01 |
| 34 | 32 (1) | 23.9 | 0.05 | 0.03 | 0.00 | −0.03 | −0.01 | −0.03 | −0.03 |

- **In 7, 16, 23, 28 and 34 the day difference vanishes at matched poses.** The 30 Nov requests nearest the
  2 Dec hover hold as well, for GPM (NNN ≤ 0.02) and shift8 (0.00).
  - So the record's "not height, not x-y" holds pooled over scenes, but not within these five.
  - There, the 30 Nov openings came at poses the 2 Dec arm never reached.
- **Where the gap exists, the wrist image carries it** (3, 70, 73, 64).
  - On 70 it holds in the near pairs too: 23 pairs ≤ 15 mm apart give G 1.00 and R_wrist 0.84.
  - But j6 differs by 0.63 rad there, so the wrist sees the plate turned about 36°.
- **The state does nothing, in either direction or set.**
  - R_state +0.002 [−0.028, +0.042]; K_state +0.003 [−0.028, +0.036].
  - j6 alone: −0.049 [−0.137, +0.023]; the gripper width alone: +0.008 [−0.006, +0.032].
  - The reported joints, wrist yaw included, do not move the release on these observations. The images do.
- **Interactions are small.** All four interval endpoints lie within ±0.07; the main effects follow the single
  swaps: M_wrist +0.159 (primary) and +0.253 (secondary).
- **Global colour is small even where read descriptively.** Primary C_wrist is +0.021 [+0.005, +0.038], against
  R_wrist +0.143.
- **Delay, directly** (GPM, timing classes over the executed ticks 1–8 and the plan's 16):
  - **2 Dec observations (primary DDD):** 11 % of samples plan an executed opening, 73 % plan it later in the
    chunk, 16 % never.
  - **30 Nov wrist image added:** 24 % of the late plans move into the executed ticks.
  - **2 Dec wrist image put into the 30 Nov observations (secondary):** 58 % of the executed openings become
    late; with both 2 Dec cameras, 63 %.
- **shift8 points the same way, more weakly.**
  - Secondary K_wrist +0.175 [+0.096, +0.249].
  - Its gap is unresolved: scene 3 reverses (DDD 1.00 against NNN 0.32), and its other gaps are small.
- **Checks:**
  - The absolute rule (held + 10 mm) and a relative one (peak executed width − supplied width > 10 mm) agree on
    ≥ 96 % of samples in every cell.
  - Scoring against the partner's threshold moves the contrasts by ≤ 0.05 (secondary G 0.306 → 0.256) and
    changes no sign.
  - No sample, in any cell, crosses only at tick 0.

## 4. What this changes

- **By the fixed rules, the factor is not identified.** The primary gap is unresolved because it lies in four of
  nine scenes.
- **Descriptively, the release on these observations is decided by what the wrist camera sees.**
  - The state does not decide it, and neither does the wrist image's global colour.
  - In five scenes, matching the pose removes the day difference.
  - So the likely factor is **where and how the gripper hovered** (2 Dec 3–25 mm higher by scene median, 13 mm
    across scenes; turned 0.47–0.63 rad differently on 70 and 73), seen through the wrist camera. Light is less likely.
  - Light direction and shadows in the wrist view are not excluded: only global colour was tested.
- **For §7 of the diagnosis record:**
  - **Light protocol:** not supported as the first fix.
  - **Recipe (executed-prefix weighting):** still supported and not tested. The wrist view moves the onset across
    tick 8 in both directions.
  - **Grasp and hover pose:** now the leading candidate.
- **Whether the hover pose comes from GPM or from the day cannot be told offline.** The 2 Dec poses are GPM's own
  and the 30 Nov ones shift8's. A same-day arm session alternating the two models on the same scenes would
  separate them.
- **Not shown:**
  - one training seed;
  - held-out scenes only;
  - swapped inputs disagree by about 2 cm and up to 0.6 rad of pose;
  - the pose explanation is descriptive, from five scenes;
  - nothing about seq_ft.

## 5. Files

```
results/piper_rollouts/2026-12-02/diag/gpm_grape/
  release_swap.json            # readings, all contrasts, per-scene table, near/far, transitions, gate, pairs
  release_swap_gripper.npz     # every sampled 16-tick gripper trace, per model and input key
  release_swap.log
  release_swap_scenes64_seeds2.json, release_swap_gripper_scenes64_seeds2.npz   # the smoke
```
