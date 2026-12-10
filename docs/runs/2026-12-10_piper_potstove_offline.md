# Piper pot_stove (Tue 8 – Thu 10 Dec): offline, the forward GPM model learned pot_stove with less error than pot_stove alone (held-out 0.0273 against 0.0304 rad) and again moved sausage most (0.0243 → 0.0303, worse on 10 of 10 scenes). In the reverse order, pot_stove's error rose only to 0.0324, but its opening and reach drifted, and grape deferred carrot's release (executed 0.47 → 0.02). No arm run yet

**Status: exploratory, ahead of F2–F4** (`thesis_plan.md`, Workstream F). The first training on the new Piper task
`pot_stove_trim2_ho10_336` ("pick up the pot and put it on the stove"). The queue trained three models: pot_stove
alone, a forward four-task model (grape → carrot → sausage → pot_stove) and a reverse one (pot_stove → sausage →
carrot → grape). Push is parked and is in neither curriculum. Offline checks only. No pass rule was fixed for this
queue: the plan listed what the morning review reads, and left the choice to the arm. One seed and one method (GPM
e999). There is no seq_ft contrast, so nothing here separates GPM's share of the retention from the task's own.
- **Code:** `8699f27` on `piper-table2` (registry, both curricula, `scripts/hw/piper_stats_fit.py`, the queue
  `scripts/queue_piper_potstove.sh`, tests). All three runs' `git_sha` is `8699f27`.
- **Plan:** `~/.claude/plans/now-plan-this-choose-splendid-tower-of-46b84694-7dce-4c02-b3c2-6d2ddc01d82e.md`
  (8 Dec; two GPT reviews were evaluated in it).
- **Window:** `gpu_window_1208_1637` (`queue_window.sh --deadline 2026-12-10T13:00:00+01:00 --no-e3 --piper-queue
  potstove`), Tue 8 Dec 16:37 – Thu 10 Dec 03:44, **"QUEUE DONE ok"**, `WINDOW DONE piper=0 e3=- gpu_idle=yes`. Every
  step exited 0 on its first try; there was no reboot (up 12 days) and no Xid in the kernel log; the GPU peaked at
  84 °C. The logs are in `results/piper_queue/potstove/queue_20261208_163754/`; `queue_20261208_163738/` holds the
  preflight-only run before it.

## 1. The data and the three runs

`~/piper_datasets/pot_stove`, recorded Tue 8 Dec on table2: 120 demos. Registered in `8699f27`:
- episode 109 is left out: the operator's hand and the leader gripper show past the mask's slanted edge;
- 10 held out by carrot's rule, fixed before training: raw 5, 16, 27, 38, 49, 60, 71, 82, 93, 104 (every 11th from 5,
  the first ten);
- 109 train, 23,572 trimmed training frames.

All runs use the shift8 recipe (daylight 0.3, shadows 0.5 with the table2 maps at share 0.5, 8 px shift, AMP).

| | **Pot_stove alone** | **Forward GPM e999, stage 3** | **Reverse GPM e999** |
|---|---|---|---|
| Run | `results/piper_potstove/shift8/single__piper__pot_stove_trim2_ho10_336__seed0` | `results/piper_cl/piper_grape_carrot_sausage_potstove__gpm_projected_adam_e999__seed0` | `results/piper_cl/piper_potstove_sausage_carrot_grape__gpm_projected_adam_e999__seed0` |
| Start | pretrained encoders, the rest new (gate0) | e999's `stage2.pt` (`3da1c3e86bf97c31…`, 25 of 30 on the arm on 7 Dec), its three memories restored | stage 0 adopts alone's `final.pt`: 656 tensors, 0 different (`identity_stage0.json`) |
| Steps | 36,200 | 36,200 on pot_stove | sausage 72,400, carrot 36,200, grape 36,200 |
| Stats | pot_stove's own | grape's, frozen; pot_stove fits them (`results/piper_potstove/stats_fit_fwd.json`) | pot_stove's, frozen. The gate passed before the run: sausage, carrot and grape fit them (max \|p1, p99\| 2.61, 3.77, 3.62 against a limit of 10; `stats_fit_rev.json`) |
| Checkpoint | `checkpoints/final.pt` (`3e84dffa7b38bf97…`) | `checkpoints/stage3.pt` (`d1084b602049093d…`) | `stage0.pt` `5dd6692625f67bc5…` (alone's weights in another file), `stage1.pt` `b7dabe864740126f…`, `stage2.pt` `80498d09a7872f3d…`, `stage3.pt` `bddd38c22928736b…` |
| Time | Tue 16:38–22:10, 5 h 32 min | 22:10–03:55 Wed; training 5 h 42 min (0.57 s/step) | 04:28 Wed – 03:23 Thu, 22 h 55 min; training 11 h 18 min + 5 h 42 min + 5 h 45 min |

The forward checks ran 03:55–04:28 Wed, the stats gate at 04:28, and the reverse checks 03:23–03:44 Thu. The reverse
run started at 04:28, well before its latest admissible start (about 11:15 Wed).

**The training budgets differ between the orders,** so no difference below is from order alone:
- **grape:** in the forward run it is the F1 grape model (45,000 steps), adopted through the grape → carrot run; in the
  reverse run it is trained for 36,200 steps as the last stage;
- **pot_stove:** in the forward run it is trained from a policy already fitted to three table2 tasks; in the reverse
  run it is adopted from pot_stove alone;
- **sausage (72,400) and carrot (36,200)** have the same steps in both orders, but a different number of later tasks
  (forward: sausage 1, carrot 2; reverse: sausage 2, carrot 1).

## 2. Pot_stove on its 10 held-out demos

Joint MAE over the 8 executed ticks (rad). "Last command" means holding the last command, the baseline.

| Scene (raw) | 5 | 16 | 27 | 38 | 49 | 60 | 71 | 82 | 93 | 104 | **All** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Alone (= reverse stage 0) | 0.0207 | 0.0246 | 0.0173 | 0.0276 | 0.0346 | 0.0272 | 0.0420 | 0.0260 | 0.0284 | 0.0549 | **0.0304** |
| Forward, stage 3 | 0.0209 | 0.0254 | 0.0210 | 0.0271 | 0.0264 | 0.0272 | 0.0321 | 0.0236 | 0.0338 | 0.0364 | **0.0273** |
| Reverse, stage 1 (after sausage) | 0.0254 | 0.0243 | 0.0271 | 0.0292 | 0.0311 | 0.0309 | 0.0327 | 0.0282 | 0.0321 | 0.0420 | 0.0302 |
| Reverse, stage 2 (after carrot) | 0.0250 | 0.0273 | 0.0260 | 0.0357 | 0.0317 | 0.0334 | 0.0355 | 0.0285 | 0.0342 | 0.0443 | 0.0321 |
| Reverse, stage 3 (after grape) | 0.0252 | 0.0304 | 0.0304 | 0.0322 | 0.0321 | 0.0336 | 0.0352 | 0.0287 | 0.0349 | 0.0422 | **0.0324** |
| Last command | 0.0434 | 0.0413 | 0.0516 | 0.0472 | 0.0456 | 0.0414 | 0.0541 | 0.0451 | 0.0538 | 0.0525 | 0.0474 |

- **The forward model is lower on average, but not scene by scene:** lower than alone on 5 of 10 (38, 49, 71, 82,
  104), higher on the other 5 (60 by less than 0.0001). The gain comes from alone's three worst scenes (49, 71, 104).
  Alone is above the baseline on 104 (0.0549 against 0.0525); the forward model is below it on all 10.
- **The forward model fits its training demos less closely:** training episodes 0–9, alone 0.0072, forward 0.0119.
  Its held-out error is 2.3× its training error; alone's is 4.2×. Carrot and push showed the same pattern on 1 and
  8 Dec: the continued model started from a policy already fitted to this table, arm and cameras. That this explains
  the gap is untested.
- **Against the baseline:** alone 0.64 of holding the last command, forward 0.58, reverse stage 3 0.68. For comparison:
  sausage alone 0.62, carrot alone 0.63, the F1 grape model 0.67, push alone 0.85.
- **Gripper MAE:** alone 3.56 mm, forward 3.06, reverse stage 3 4.80.

**Relit** (`front_maps_wrist`; clean light gives the same reading):

| | Alone | Forward | Reverse stage 3 |
|---|---|---|---|
| Joint MAE | 0.0305 | 0.0275 | 0.0332 |
| Approach MAE (the 2 s before the close) | 0.028 | **0.017** | 0.027 |
| Plausible reach | 0.90 | 0.89 | **0.58** |
| Reach cosine | 0.74 | 0.76 | **0.38** |
| Opening recall / deferred / premature | 0.62 / 0.38 / 0.27 | 0.69 / 0.31 / 0.32 | **0.03 / 0.92** / 0.00 |
| Release recall / premature | 1.00 / 0.00 | 1.00 / 0.00 | 0.90 / 0.00 |

- **The reverse model's opening comes a chunk late.** The opening is the gripper's first widening past 20 mm, before
  the grasp. In clean light it falls on an executed tick in 1 of 10 scenes and on the unexecuted ticks 9–16 of that
  chunk in the other 9. Alone falls on an executed tick in 6 and on the unexecuted ticks in 4. A late opening is not
  a missing one: the next chunk, about 0.5 s later, can still open.
- **The reverse model's first moving chunk points the recording's way less often:** in 6 of 10 scenes in clean light
  (alone 9), at a cosine of 0.40 (alone 0.73).
- **The forward model's approach before the close is the closest of the three** (0.017 against 0.028).

## 3. Forward: the earlier tasks before pot_stove (e999 `stage2.pt`) → after (`stage3.pt`)

Each task's 10 held-out demos (the scenes of the 7 Dec arm session); joint MAE over the executed ticks.

| | Sausage | Carrot | Grape |
|---|---|---|---|
| Joint MAE (rad) | 0.0243 → **0.0303** (+25 %) | 0.0275 → 0.0294 (+7 %) | 0.0303 → 0.0322 (+6 %) |
| Scenes worse | **10 of 10** (rise up to 0.0093) | 8 of 10 (up to 0.0066) | 9 of 10 (up to 0.0064) |
| Gripper MAE (mm) | **5.11 → 8.05** | 5.80 → 6.51 | 7.07 → 8.19 |
| Training episodes 0–9, joint | 0.0095 → **0.0244** (last command 0.0308) | 0.0128 → 0.0181 | 0.0183 → 0.0233 |
| Training episodes 0–9, gripper (mm) | **2.48 → 9.06** | 2.55 → 4.30 | 4.28 → 5.60 |
| Last command (held out) | 0.0413 | 0.0468 | 0.0417 |
| Reference | sausage alone 0.0254 / 4.88 mm | carrot alone 0.0293 / 6.04 mm | F1 grape model 0.0278 |
| After push instead (8 Dec, same start) | 0.0323 | 0.0312 | 0.0327 |

- **Sausage repeats push's pattern:** worse on all 10 scenes, and worse than sausage alone on all 10 (alone
  0.0181–0.0325, stage 3 0.0234–0.0381). On its training episodes it lost most of its fit, close to holding the last
  command. **Its gripper error rose most:** held out 5.11 → 8.05 mm, training 2.48 → 9.06 mm. Push moved it less
  (5.63 mm held out).
- **Carrot (0.0294) is level with carrot alone (0.0293),** worse than it on 4 of 10 scenes. Grape is above the F1 grape
  model (0.0322 against 0.0278). Both stay well below holding the last command.
- **Each joint error is lower than after push,** but there is one seed of each.

**Relit** (`front_maps_wrist`, before → after):

| | Sausage | Carrot | Grape |
|---|---|---|---|
| Approach MAE | 0.021 → 0.025 | 0.021 → 0.022 | 0.022 → 0.023 |
| Plausible reach | 0.94 → 0.99 | 0.89 → 0.89 | 0.62 → 0.71 |
| Reach cosine | 0.74 → 0.74 | 0.78 → 0.79 | 0.50 → 0.57 |
| Opening recall / deferred | 0.58 / 0.35 → 0.69 / 0.21 | 0.72 / 0.28 → 0.92 / 0.08 | 0.41 / 0.40 → 0.48 / 0.32 |
| Release recall / premature | 1.00 / 0.07 → 1.00 / **0.28** | 0.89 / 0.00 → 0.96 / 0.04 | 1.00 / 0.11 → 0.99 / **0.44** |

Sausage alone, for reference: plausible reach 0.82, reach cosine 0.75, release recall / premature 1.00 / 0.09.
- **Unlike after push, reach and opening did not fall.** Push had dropped plausible reach to 0.72 (sausage) and 0.71
  (carrot).
- **Premature releases rose for grape and sausage.** A premature release is a carry-time opening: a chunk starting in
  the carry opens on an executed tick more than 1 s before the recorded release, so the object would drop. In clean
  light this happens in 4 of 10 grape demos (before: 1) and 2 of 10 sausage demos (before: 1).

**Grape's start check** (the 24 Nov grape rollouts replayed, grape's instruction): it leaves home within 2 s in
0.98–1.00 of rollouts under sun, transition and demo light (before: transition 0.94). Pot_stove's own departure is not
covered offline, because `piper_start_check.py` replays grape's scenes; the arm will show it.

**The release pair check, stage 2 → stage 3 ("after pot_stove")**, `release_check/pair.json`, 16 seeds per input:

| Inputs | Executed | Late | Never | Paired: executed | Paired: late → never minus never → late | Reading |
|---|---|---|---|---|---|---|
| Grape, logged arm requests 2 Dec (9 scenes, 335) | 0.16 → **0.35** | 0.63 → 0.38 | 0.21 → 0.27 | **+0.19 [+0.09, +0.28]** | +0.06 [−0.05, +0.19] | not worse |
| Grape, logged arm requests 30 Nov (10 scenes, 184) | 0.55 → 0.64 | 0.28 → 0.19 | 0.16 → 0.17 | +0.09 [−0.06, +0.24] | +0.01 [−0.06, +0.07] | not worse |
| Grape, held-out demos (10) | 0.70 → 0.76 | 0.25 → 0.20 | 0.05 → 0.04 | +0.05 [−0.05, +0.16] | +0.01 [−0.01, +0.05] | not worse |
| Carrot, held-out demos (10) | 0.33 → **0.44** | 0.31 → 0.22 | 0.35 → 0.34 | **+0.11 [+0.04, +0.19]** | −0.01 [−0.04, +0.02] | not worse |

- **Releases moved earlier, the opposite of push:** the planned opening starts 1.66 ticks earlier on carrot's demos
  [−2.33, −0.93] and 1.11 earlier on grape's [−2.22, −0.02]. After push, carrot's had moved 0.68 ticks later.
- **Earlier is not only better.** Read with the relit check above, grape's earlier releases come with more carry-time
  openings (premature 0.11 → 0.44): on the arm this could show as a grape dropped before the plate. Sausage's two
  releases are not covered by the pair check.

## 4. Reverse: the forgetting matrix

Held-out joint MAE (rad) after each stage. The last two columns give each task's single-task reference and its error
in the forward run's last checkpoint.

| Task \ after stage | 0: pot_stove | 1: sausage | 2: carrot | 3: grape | Single-task | Forward stage 3 |
|---|---|---|---|---|---|---|
| Pot_stove | 0.0304 | 0.0302 | 0.0321 | 0.0324 | 0.0304 | 0.0273 |
| Sausage | | 0.0254 | 0.0276 | 0.0292 | 0.0254 | 0.0303 |
| Carrot | | | 0.0273 | 0.0294 | 0.0293 | 0.0294 |
| Grape | | | | 0.0289 | 0.0278 (45,000 steps) | 0.0322 |

Training episodes 0–9, same layout:

| Task \ after stage | 0 | 1 | 2 | 3 | Forward stage 3 |
|---|---|---|---|---|---|
| Pot_stove | 0.0072 | **0.0227** | 0.0238 | 0.0264 | 0.0119 |
| Sausage | | 0.0050 | 0.0107 | 0.0153 | 0.0244 |
| Carrot | | | 0.0106 | 0.0227 | 0.0181 |
| Grape | | | | 0.0148 | 0.0233 |

- **Pot_stove under sausage lost its training fit without moving its held-out average.** Training episodes rose 3.2×
  (0.0072 → 0.0227), the probe 12× (§5), while the held-out error stayed flat (0.0304 → 0.0302, worse on 6 of 10
  scenes). Its timing moved instead (§2, relit). It then rose under carrot (worse on 8 of 10) and grape (7 of 10).
  From alone to stage 3 it is worse on 7 of 10 scenes, by up to 0.0131 (scene 27).
- **Sausage rose at each later stage:** worse on 10 of 10 scenes after carrot and 9 of 10 after grape. At stage 3 it
  is worse than sausage alone on all 10.
- **Carrot after grape:** worse on 9 of 10 scenes; it ends level with carrot alone (0.0294 against 0.0293).
- **In each order, the task trained last has a lower error than in the other order:** pot_stove in the forward run
  (lower than reverse on 10 of 10 scenes), grape in the reverse run (lower than forward on 9 of 10, with fewer steps
  than the F1 model). Sausage and
  carrot end within 0.0011 of each other in the two orders (sausage worse in reverse on 4 of 10, carrot on 5 of 10).

**Relit at stage 3** (`front_maps_wrist`; pot_stove is in §2):

| | Sausage | Carrot | Grape |
|---|---|---|---|
| Approach MAE | 0.029 | 0.020 | 0.021 |
| Plausible reach / reach cosine | 0.86 / 0.72 | 0.90 / 0.75 | 0.59 / 0.60 |
| Opening recall / deferred / premature | 0.73 / 0.26 / 0.07 | 1.00 / 0.00 / **0.65** | 0.44 / 0.41 / 0.00 |
| Release recall / premature | 1.00 / 0.10 | **0.64** / 0.00 | 0.91 / 0.01 |

**The release pair check on carrot, stage 2 → stage 3 ("after grape")**, `release_check/pair_carrot.json`:

| Inputs | Executed | Late | Never | Paired: executed | Paired: late → never minus never → late | Reading |
|---|---|---|---|---|---|---|
| Carrot, held-out demos (10) | **0.47 → 0.02** | 0.21 → 0.29 | **0.32 → 0.68** | **−0.45 [−0.63, −0.24]** | **+0.20 [+0.12, +0.28]** | **deferral worse after grape** |

- **Training on grape deferred carrot's release:** the planned opening starts 5.67 ticks later [+3.43, +7.88], and
  requests that never release rise from a third to two thirds. This resembles e99 after sausage on 4–5 Dec (never
  25 → 79 % on these demos), the finding that led to the replay-free variants, e999 among them.
- **The comparison on the arm:** before pot_stove, the forward model's carrot read 0.33 executed / 0.35 never, and
  placed 9 of 10 on 7 Dec. The reverse model's carrot reads 0.02 / 0.68.
- **Grape's start check** (reverse stage 3): it leaves home within 2 s in 0.98–1.00 of rollouts under all three
  lights.

## 5. The probe and the memory

**Probe:** a fixed batch of 64 training windows per earlier task, every 1,000 steps; in-sample.

Forward, during pot_stove:

| Step | 0 | 8,000 | 16,000 | 24,000 | 32,000 | 36,000 | After push (8 Dec) |
|---|---|---|---|---|---|---|---|
| Sausage | 0.030 | 0.098 | 0.147 | 0.172 | 0.183 | **0.183 (6.1×)** | 0.115 (3.8×) |
| Carrot | 0.039 | 0.056 | 0.064 | 0.069 | 0.073 | 0.073 (1.9×) | 0.084 (2.2×) |
| Grape | 0.186 | 0.199 | 0.211 | 0.222 | 0.225 | 0.225 (1.21×) | 0.216 (1.16×) |

On the probe, pot_stove moved sausage further than push did, while sausage's held-out error after it is lower (0.0303
against 0.0323): the in-sample probe and the held-out check disagree on which fourth task harmed sausage more.

Reverse:
- **During sausage (72,400 steps):** pot_stove 0.021 → 0.259 (12×), still rising at 64,000 (0.256).
- **During carrot:** pot_stove 0.259 → 0.210 (falls), sausage 0.024 → 0.066 (2.7×).
- **During grape:** pot_stove 0.210 → 0.223, sausage 0.066 → 0.101, carrot 0.031 → 0.126 (4.1×).

**Memory** (`method/gpm_logs_task*.json`, 91 layers):

| Run, task | New task's input energy inside the memory (median, min) | Gradient inside, end (median) | Max residual / bound | Mean fill after | Layers ≥ 90 % | Exhausted |
|---|---|---|---|---|---|---|
| Forward, pot_stove (task 3) | 99.78 %, 99.34 % | 0.998 | 0.11 | 0.838 → 0.852 | 58 → 58 | 2 |
| Push, for comparison (8 Dec) | 99.69 %, 99.35 % | 0.997 | 0.11 | 0.838 → 0.854 | 58 → 59 | 2 |
| Reverse, pot_stove (task 0, adopted) | (empty memory) | n/a | n/a | 0 → 0.290 | 0 → 1 | 1 |
| Reverse, sausage (task 1) | 93.1 %, 86.6 % | 0.939 | 0.08 | 0.290 → 0.810 | 1 → 54 | 2 |
| Reverse, carrot (task 2) | 99.53 %, 98.71 % | 0.995 | 0.11 | 0.810 → 0.842 | 54 → 58 | 2 |
| Reverse, grape (task 3) | 99.68 %, 99.23 % | 0.997 | 0.12 | 0.842 → 0.860 | 58 → 58 | 2 |

- **In both orders the projection held** (residuals at most 0.12 of the bound).
- **After the second task, every new task's inputs lie almost wholly inside the memory,** so it is learned in the last
  fraction of a percent of the input space, as push was. Pot_stove's memory alone already covers 93 % of sausage's
  input energy.
- **Where the drift comes from is not measured.** The projection protects each memory at 0.999 of the energy captured
  when it was built. The memory check of 5 Dec (`piper_release_check.py memory`) has not been run for sausage, or for
  reverse carrot.

## 6. What it shows, and what not

- **Shown, offline:**
  - both new models learned pot_stove. The forward model has the lowest held-out error of the three (0.0273), but is
    lower than pot_stove alone on only 5 of 10 scenes;
  - the forward run moved all three earlier tasks again. Sausage moved most: worse on all 10 scenes, now worse than
    sausage alone, with its gripper error up from 5.1 to 8.1 mm. Releases moved earlier on carrot and grape, with more
    carry-time openings on grape (0.11 → 0.44 relit);
  - in the reverse run the first task, pot_stove, kept its held-out average (0.0304 → 0.0324) but lost its timing:
    the opening falls a chunk late on 9 of 10 scenes, and the reach direction is weaker. Training on grape deferred
    carrot's release, much as e99 did after sausage;
  - in each order the last task has the lowest error against the other order;
  - the GPM mechanics behaved as designed: projection within bound, memories extended, adoption bit-identical, the
    stats gate passed before the reverse run.
- **Not shown:**
  - anything on the arm. e999 `stage2.pt`'s offline numbers were close to its references, and it placed 25 of 30;
  - an effect of order. The budgets differ (§1), there is one seed, and the last task always benefits from its
    position;
  - forgetting caused by GPM's choices rather than by the tasks themselves: no seq_ft contrast, one threshold;
  - pot_stove's departure from home (no offline check covers it), and sausage's two releases.

## 7. Next: the arm session (from the 8 Dec plan)

- **Pot_stove on its 10 held-out scenes** (raw 5, 16, 27, 38, 49, 60, 71, 82, 93, 104), set up from the recorded first
  frame. Three models, one run per scene:
  - alone, `final.pt`, from the Policy tab;
  - forward, `stage3.pt`, from the Policy tab: pot_stove is its own last task, so `serve_piper.py`'s default task
    serves it;
  - reverse, `stage3.pt`, served by hand with `--task pot_stove_trim2_ho10_336` (the Policy tab passes no `--task`):
    ```
    .venv/bin/python scripts/hw/serve_piper.py --checkpoint results/piper_cl/piper_potstove_sausage_carrot_grape__gpm_projected_adam_e999__seed0/checkpoints/stage3.pt --task pot_stove_trim2_ho10_336
    ```
- **What offline points at, for the arm to settle:**
  - the reverse model's late opening and weaker reach on pot_stove;
  - the forward model's gains on scenes 49, 71 and 104, where alone is worst.
- **If time allows, the forgetting on the arm:**
  - forward `stage3.pt` on sausage (worse on 10 of 10 offline; premature releases up), served with
    `--task sausage_pan_lid_trim2_ho10_336`;
  - reverse `stage3.pt` on carrot (release deferral), served with `--task carrot_pot_trim2_ho10_336`;
  - forward `stage3.pt` on grape (more carry-time openings).
- **Afterwards:** memory notes and the Wasabi backup re-run. `pot_stove` has been on the private HF repo since 8 Dec.

## 8. Files

```
results/piper_queue/potstove/queue_20261208_163754/
  queue.log, check_resume.log, gpu.csv, stats_fit.log, stats_fit_fwd.log, stats_gate.log
  train_alone.log, train_fwd.log, train_rev.log
  offline_*.log, relight_*.log, start_{fwd,rev}_grape.log, release_pair_{fwd,rev}.log
results/piper_potstove/
  stats_fit_fwd.json, stats_fit_rev.json
  shift8/single__piper__pot_stove_trim2_ho10_336__seed0/
    checkpoints/final.pt (+ step_015000.pt, step_030000.pt), stats.json
    offline_check.json, relight_check.json
results/piper_cl/piper_grape_carrot_sausage_potstove__gpm_projected_adam_e999__seed0/
  checkpoints/stage3.pt, resume.json, stats.json
  offline_check_{pot,sausage,carrot,grape}.json, relight_check_{pot,sausage,carrot,grape}.json
  start_check_grape.json, release_check/pair.json
  train/stage3_record.json, train/stage3_probes.json
  method/memory_task3.pt, method/gpm_logs_task3.json
results/piper_cl/piper_potstove_sausage_carrot_grape__gpm_projected_adam_e999__seed0/
  checkpoints/stage{0,1,2,3}.pt, identity_stage0.json, stats.json
  offline_check_s{1,2,3}_*.json, relight_check_{pot,sausage,carrot,grape}.json
  start_check_grape.json, release_check/pair_carrot.json
  train/stage{0,1,2,3}_record.json, train/stage{1,2,3}_probes.json
  method/memory_task{0,1,2,3}.pt, method/gpm_logs_task{0,1,2,3}.json
results/gpu_window/logs/window_20261208_163753/window.log
```
