"""Task registry for the AgileX Piper recordings (suite ``"piper"``, thesis plan F1).

:class:`~flowcl.data.tasks.TaskRef` dispatches the ``piper`` suite here, so ``gate0``
and ``train_on_tasks`` run unchanged on the robot's recordings. Each task names the
LeRobot folders it is built from, pinned by a content fingerprint (there is no dataset
revision), plus the raw episodes left out and why. ``scripts/prepare_piper.py --build``
turns a task into the HDF5 cache :mod:`flowcl.data.piper_adapter` reads.

Cache episodes are numbered in registry order (sources in order, raw episodes ascending,
exclusions skipped), then each source's ``held_out`` episodes. The last ``holdout`` of them
are never trained on: they supply the offline open-loop check and the rollouts'
initial-condition photos.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from flowcl.utils.libero_paths import repo_root

SUITE = "piper"


@dataclass(frozen=True)
class PiperSource:
    # Folder under the raw root.
    folder: str
    # flowcl.data.piper_adapter.source_fingerprint of the folder.
    sha256: str
    # Raw episode indices left out (reasons in the task's notes).
    exclude: tuple[int, ...] = ()
    # Raw episode indices moved to the end of the cache, to be held out by name.
    held_out: tuple[int, ...] = ()


@dataclass(frozen=True)
class PiperTask:
    name: str
    # The instruction the policy is conditioned on. The recordings' own label is kept in
    # the cache (``raw_labels``) but may be wrong.
    language: str
    sources: tuple[PiperSource, ...]
    # Episodes after exclusions, over all sources.
    n_episodes: int
    holdout: int
    notes: str = ""
    # The embodiment config (configs/embodiment/) the cache is built and trained with. It
    # fixes the image masks, so two tasks on the same recordings can differ only in it.
    embodiment: str = "agilex_piper"
    # When set, every episode starts one frame before its first action that moves a joint
    # more than this (rad) from the episode's first action: the wait at home is dropped
    # (flowcl.data.piper_adapter.start_of_motion). Actions are kept as recorded.
    trim_start_rad: float | None = None
    # When set, every episode ends one frame after its last action that moves a joint more
    # than this (rad) from the episode's final action: the hold at home before the episode
    # was saved is dropped (flowcl.data.piper_adapter.end_of_motion).
    trim_end_rad: float | None = None

    @property
    def n_train(self) -> int:
        return self.n_episodes - self.holdout


# The 30 Oct 2026 sessions, labelled 'pick the sausage'. Every demo puts the sausage in the
# pot and then the lid on the pot, from and back to the home pose. pick_sausage episode 0
# was filmed with the front camera in another pose; episode 15 is a 3.7 s arm return with
# no task. The v3 session's operator is faster (22-33 s per episode against 24-47 s).
PICK_SAUSAGE = PiperSource(
    folder="pick_sausage",
    sha256="31459649316c92d4884883d65d030531f56f8e0d60bb2e9f84112dc6ac587202",
    exclude=(0, 15),
)
PICK_SAUSAGE_V3 = PiperSource(
    folder="pick_sausage_v3",
    sha256="4618ba974fb38292b077f70c27700798acdc85a3d6eeb7128999d615d248cf40",
)
# The 2 Nov 2026 session, the same task (episode 0 labelled 'pick the sausage', the rest
# 'pick up the sausage'). The arm starts from a lower pose than on 30 Oct (joint 2 at 0.01
# rad, not 0.52), so it sits lower in the front camera; the camera and table are unchanged
# (sausage pixel to pick position matches 30 Oct to 9 mm). The lid starts off the pot.
# Episode 0 ends with the arm over the pot, not at home.
PICK_SAUSAGE_V4 = PiperSource(
    folder="pick_sausage_v4",
    sha256="9e059e744398f1d953daaa2474090c461518a1cce063b2c5d7f2cd6917b2778d",
)
SAUSAGE_POT_LID = "put the sausage in the pot and cover it with the lid"
# The 2 Nov 2026 afternoon session (16:53-17:22), labelled 'pick up the milk'. Every demo
# picks a small milk carton off the table, puts it on the plate and returns home; the
# carton and plate positions vary. The plate is turquoise-blue on both cameras.
PICK_MILK = PiperSource(
    folder="pick_milk",
    sha256="b198239c8ad825fa38cc45ac427fcb812b7099586a9ca54330f56e21c942daf2",
)
MILK_PLATE = "pick up the milk carton and put it on the blue plate"
# The 3 Nov 2026 midday session (12:14-12:59, daylight), labelled 'pick up the grape and put
# it on blue plate'. Every demo picks a grape off the table and puts it on the blue plate.
PICK_GRAPE = PiperSource(
    folder="pick_grape",
    sha256="a7318705b9430b0fcf6f0e8210c2521ce75ac893a9ac836f08f410c7f73f5c0f",
)
GRAPE_PLATE = "pick up the grape and put it on the blue plate"
# The 6 Nov 2026 session (16:30-17:21, same light and camera as pick_grape), 51 episodes placed
# by the map of runs/2026-11-06_piper_replan.md, twice as slow as pick_grape, the leader closed
# fully, and each demo holds 1.5 s at home. Episode 16 stops over the plate and never goes home.
# Held out from each zone of the map: 38, 41 (zone 1), 24, 27 (zone 2), 31 (zone 3).
PICK_GRAPE_V2 = PiperSource(
    folder="pick_grape_v2",
    sha256="afc7085bc3e2a9d637a84f8f3de7f98321638f8385213f907b870681057f762d",
    exclude=(16,),
    held_out=(24, 27, 31, 38, 41),
)
# The 23 Nov 2026 sessions (15:43-18:21) on the second, white table, labelled 'pick up the purple grape and
# put it on blue plate'. The front camera sits in a new pose (agilex_piper_table2_336), so these demos do not
# share an image frame with the grape sessions above. 90 episodes, each one pick-and-place: the grape held at
# about 50 mm, back home, 1.4-1.8 s at home at the end; the camera held within about 1 px. Episodes 50-89 were
# placed by a map to fill the image's right side, the area near the base and the band right of the mask.
# Episode 0 starts with the gripper 40 mm open; 55 places on, and 56 picks from, the far +y edge (y +435 mm,
# image x ~150), visible below the mask.
NEW_GRAPE = PiperSource(
    folder="new_grape",
    sha256="531cac7103e23c3946f44726fdb481ea0b81b6aff4acc9991b67d45babb844b8",
)
# The same recordings with 10 episodes held out (24 Nov, to rank the shadow and trim variants on unseen
# scenes): the k-means medoids (k = 10, seed 0, k-means++ start) of the demos' grape and plate start
# pixels in the front view (scripts/hw/piper_session_diag.py scenes), with episode 0 (starts with the
# gripper open) and 55-56 (the far +y edge, not a test target) left out of the candidates. Each held-out
# grape is 3-29 px and each plate 2-25 px from the nearest training one.
NEW_GRAPE_HO10 = PiperSource(
    folder="new_grape",
    sha256="531cac7103e23c3946f44726fdb481ea0b81b6aff4acc9991b67d45babb844b8",
    held_out=(3, 7, 16, 23, 28, 34, 64, 69, 70, 73),
)
PURPLE_GRAPE_PLATE = "pick up the purple grape and put it on the blue plate"
# The 27 Nov 2026 session (16:02-16:47, same table, camera and light as new_grape, lamps on toward the end), 39
# episodes recorded to fill the two layouts where the trimmed policies failed on held-out scenes that day
# (runs/2026-11-27_piper_held_out_rollouts.md): the plate next to the base (0-11, 28-31, 37-38, the last six long
# carries) and the grape next to the plate (12-27, 34). Each checked: one grasp at 49-51 mm, released over the
# plate, start and end at the start pose, the camera within 0.6 px of new_grape's. Left out of the held-out
# comparison: 2, 17, 22, 36 lie within 45 px (grape and plate together) of held-out scenes 64, 28, 34, 7, so they
# would give those scenes away; 31 released on the plate's rim (left out everywhere). Episode 15 has the operator's
# hand in view in its last 10 frames, after the end trim's cut (frame 222 of 243).
NEW_GRAPE_2 = PiperSource(
    folder="new_grape_2",
    sha256="3570e57c2afbbd3c51e39810e69b67b552158c71f2675003c2ec6457f8e9fe7c",
    exclude=(2, 17, 22, 31, 36),
)
NEW_GRAPE_2_ALL = PiperSource(
    folder="new_grape_2",
    sha256="3570e57c2afbbd3c51e39810e69b67b552158c71f2675003c2ec6457f8e9fe7c",
    exclude=(31,),
)
# The 30 Nov 2026 evening session (18:04-19:29, lamps, dark outside), labelled 'pick up the carrot and put it in the pot':
# 114 demos (113 kept) on new_grape's white table with its front-camera pose (agilex_piper_table2_336), an orange carrot picked off
# the table and put in a steel pot. Each checked from the actions: one grasp and one release, start and end at the start
# pose (episodes 1, 3-6 and 9 start 0.02-0.05 rad from episode 0's), 3-22 ticks at home before the reach and 26-28 at
# the end, as new_grape. Joint means and spreads are within 0.06 rad of new_grape_2's, the gripper in the same 0-0.1 m.
# Held out: every 11th demo from 5, fixed before any training (30 Nov), to score unseen scenes offline and on the arm.
# Episode 83 is left out: its 229 data rows are uniform at 15 fps, but both videos give it 257 frames (the 28 extra are
# somewhere in its span, so frames and rows cannot be paired); the episodes after it line up again.
CARROT_POT = PiperSource(
    folder="carrot_pot",
    sha256="927e9fdddb4abfa0e5d09d5f465b7f2451beebd7f664a5a28269bfbb3a330879",
    exclude=(83,),
    held_out=(5, 16, 27, 38, 49, 60, 71, 82, 93, 104),
)
CARROT_POT_LANG = "pick up the carrot and put it in the pot"
# The third task (F2), recorded Thu 3 Dec 2026 to 18:59, labelled 'put the sausage in the pan and cover it with the lid': 126
# demos on new_grape's white table with its front-camera pose (agilex_piper_table2_336). The sausage is picked and put in a
# small steel pan (not the carrot pot, though it looks alike), then the pan's own lid is picked by its knob and put on.
# Checked from the actions and the front video (3 Dec): every kept demo holds the sausage (38-39 mm) once, then the knob
# (20 mm), releases it, and starts and ends within 0.03 rad of episode 0's start pose; the videos hold exactly their rows;
# the camera stays within the range of episodes 0-81. Wrong ends, left out: 28 (grasped the lid first and went home
# holding it), 41 (placed the lid, then re-grasped it and carried it home).
# The operator's hand passes the front mask's slanted edge, >= 10 px in >= 7 frames (each one viewed), in 15 demos: 20, 21,
# 40, 65, 76, 78 (3 Dec, first check) and 82, 83, 93, 94, 100, 102, 107, 115, 121 (second check). They are never trained on.
# The user's choice (3 Dec, before any training): 10 of them are the held-out set, whose scenes place the objects for every
# arm test (the hand in their frames does not matter there), and all 109 clean demos train. The leaks come with far-right
# reaches (sausage y median -256 mm, against -56 mm in the clean demos), so the 5 with the sausage farthest right (82, 83,
# 94, 100, 121; y -269 to -309 mm) are left out, the rule fixed before training. The held-out scenes still lean right
# (sausage y -250 to -127 mm, one at +76 mm).
SAUSAGE_PAN_LID = PiperSource(
    folder="sausage_pan_lid",
    sha256="aafbe21f5b13bae1fdccac7ac9380225491a61a36b35a3c10b2ba7c38d2a81ff",
    exclude=(28, 41, 82, 83, 94, 100, 121),
    held_out=(20, 21, 40, 65, 76, 78, 93, 102, 107, 115),
)
SAUSAGE_PAN_LID_LANG = "put the sausage in the pan and cover it with the lid"
# The fourth task, recorded Mon 7 Dec 2026 15:45-17:14 (four sessions), the LIBERO-Goal push analogue ("push the plate to
# the front of the stove", with the objects swapped: a plate is too light to push): the carrot task's steel pot is pushed
# with the gripper shut until it touches a pink plate, on new_grape's white table with its front-camera pose
# (agilex_piper_table2_336). The first episode was recorded as 'push the pot to the red plate' and relabelled 'pink plate'
# in the dataset's meta (tasks.parquet, episodes) at the user's request before the rest; one task in all 120.
# Checked from the data and the front video (7 Dec): the gripper stays shut (0 mm) in every frame; every kept demo ends at
# the start pose with the pot upright and touching the plate (centre distance 88-127 mm by a carrot_pot homography); the
# camera stays within 1.7 px of episode 0 on the robot base. Left out: 49 (cut at 9.0 s mid-push, the arm not home). A
# hand (17, 32, 42, 60, 66, 70, 79, 108, 113) or the operator's head (37, 114) enters the frame only after the arm is
# home, in frames the end trim drops (each checked around the trim end). Scenes (robot frame): pot x 128-645 mm, y -301 to
# +265; push direction (pot to plate) away 13, away-left 13, left 12, toward-left 18, toward 14, toward-right 16, right
# 17, away-right 15 (118 detected); gap to touching median 20 cm (p10 8.7, p90 33).
# Held out: every 11th demo from 5 with 49 dropped (carrot's rule), fixed before any training (7 Dec): away-left 2, away 2,
# right 3, toward-left, toward-right, away-right 1 each (no left or toward push among them).
PUSH_POT = PiperSource(
    folder="push_pot",
    sha256="0e1d10b7a34130a8481159c4651f111f3fe9efa04ea1f5b0dba0f30beb57cbc4",
    exclude=(49,),
    held_out=(5, 16, 27, 38, 60, 71, 82, 93, 104, 115),
)
PUSH_POT_LANG = "push the pot to the pink plate"
# The fifth task, recorded Tue 8 Dec 2026 13:46-15:40 (four sessions, 120 demos), after push was parked (3 of 10 on the
# arm): the carrot task's steel pot is picked up by its rim and put on a small round steel "stove", on new_grape's white
# table with its front-camera pose (agilex_piper_table2_336). One task label in all 120.
# Checked from the data and the front video (8 Dec, results/piper_dataset_checks/pot_stove_2026-12-08/): every demo opens
# the gripper once before the grasp and once to release (no re-grasp), holds the rim at 3.9-9.2 mm, releases 141-166 mm
# up, and ends at the start pose (within 0.023 rad); 13.0-21.9 s. Each first frame is within 0.24 px (ECC, objects masked)
# of the median first frame, which is within 0.1 px of carrot_pot's and push_pot's. A hand or head (39, 63, 64, 66, 92,
# 94) enters only after the arm is home, in frames the end trim drops (each checked against the trim's cut). Left out:
# 109, where the operator's hand and the leader's gripper cross the mask's slanted edge in kept frames 66-78 (the only
# demo with skin past the mask while the arm moves; the 40-150 px hits elsewhere are the arm's orange label, viewed).
# Scenes (robot frame, the gripper at grasp and release): pot x 113-558 mm, y -315 to +202; stove x 107-562, y -335 to
# +166; carry 82-440 mm (median 229); carry direction away 15, away-left 16, left 15, toward-left 11, toward 13,
# toward-right 20, right 15, away-right 14. Pots on the robot's left (y > 50) are the thin side (14).
# Held out: every 11th demo from 5, the first ten (carrot's and push's rule; 115 trains), fixed before any training
# (8 Dec): away-left, left, toward, toward-right and away-right 2 each; pots x 113-486 on both sides.
POT_STOVE = PiperSource(
    folder="pot_stove",
    sha256="4bec32e743d8f85a64dbbe87746c1fc8a3a05e643c7db8bd6b4232ac861c68bc",
    exclude=(109,),
    held_out=(5, 16, 27, 38, 49, 60, 71, 82, 93, 104),
)
POT_STOVE_LANG = "pick up the pot and put it on the stove"


def _sized_crop(name: str, language: str, sources: tuple[PiperSource, ...], n_episodes: int, size: int,
                holdout: int = 0, trim_start_rad: float | None = None, notes: str = "") -> PiperTask:
    """A task at a larger input: the table crop at ``size`` px."""
    return PiperTask(
        name=f"{name}_crop{size}",
        language=language,
        sources=sources,
        n_episodes=n_episodes,
        holdout=holdout,
        notes=f"The table crop at {size} x {size}, so the frozen encoder's patches are finer on the table."
              + (f" {notes}" if notes else ""),
        embodiment=f"agilex_piper_crop{size}",
        trim_start_rad=trim_start_rad,
    )


# The demos wait at home before the reach (median 7 ticks in pick_grape, 9 in pick_grape_v2).
# At home the policy cannot tell how long it has waited, and on 9 Nov 14 of 26 rollouts kept
# predicting the reach 10-14 ticks ahead, past the 8 executed, and never left home. The leader
# at rest moves at most 0.024 rad, and the gripper never moves before the joints.
TRIM_START_RAD = 0.01
# Every new_grape demo also holds 1.4-1.8 s at home before it is saved (21-27 ticks): 2,088 frames
# whose next 16 targets never move, against 686 frames of wait before the reach, of which 570
# already carry the reach in their next 16 targets. On 24 Nov, in light like the demos', the
# all-90 policies stayed at the start pose in 13 of 14 rollouts (seed 1), planning no motion for
# the whole chunk (runs/2026-11-24 rollouts, second session). PiperStudio ends a rollout once the
# arm is back at the start pose, so the hold is not needed to stop.
TRIM_END_RAD = 0.01


TASKS: dict[str, PiperTask] = {
    t.name: t
    for t in (
        PiperTask(
            name="sausage_pot_lid",
            language=SAUSAGE_POT_LID,
            sources=(PICK_SAUSAGE, PICK_SAUSAGE_V3),
            n_episodes=36,
            holdout=6,
            notes="Both sessions. The hold-out is pick_sausage_v3 episodes 10-15, the latest session.",
        ),
        PiperTask(
            name="sausage_pot_lid_v3",
            language=SAUSAGE_POT_LID,
            sources=(PICK_SAUSAGE_V3,),
            n_episodes=16,
            holdout=4,
            notes=(
                "The v3 session only: trains on v3 0-11 and holds out v3 12-15. sausage_pot_lid "
                "never trains on those four either (it holds out v3 10-15), so the two are "
                "compared on identical unseen episodes (session style against demo count)."
            ),
        ),
        PiperTask(
            name="sausage_pot_lid_all",
            language=SAUSAGE_POT_LID,
            sources=(PICK_SAUSAGE, PICK_SAUSAGE_V3, PICK_SAUSAGE_V4),
            n_episodes=53,
            holdout=0,
            notes=(
                "Every usable demo of the three sessions (20 + 16 + 17), all trained on, the "
                "user's choice for the robot: nothing is held out, so the offline check has "
                "only training episodes."
            ),
        ),
        PiperTask(
            name="sausage_pot_lid_v1",
            language=SAUSAGE_POT_LID,
            sources=(PICK_SAUSAGE,),
            n_episodes=20,
            holdout=4,
            notes=(
                "The first session (pick_sausage) only: trains on its first 16 kept episodes "
                "(raw 1-14, 16, 17) and holds out raw 18-21. sausage_pot_lid trained on those "
                "four, so the common unseen ground of all Piper policies is v3 12-15."
            ),
        ),
        PiperTask(
            name="milk_plate",
            language=MILK_PLATE,
            sources=(PICK_MILK,),
            n_episodes=40,
            holdout=0,
            notes=(
                "Every demo of the milk session, all trained on (as sausage_pot_lid_all). The "
                "front camera is masked where the operator and the leader arm are."
            ),
        ),
        PiperTask(
            name="milk_plate_unmasked",
            language=MILK_PLATE,
            sources=(PICK_MILK,),
            n_episodes=40,
            holdout=0,
            notes=(
                "milk_plate with the front camera as recorded: the policy also sees the operator "
                "and the leader arm, whose pose is the action. The mask ablation."
            ),
            embodiment="agilex_piper_unmasked",
        ),
        PiperTask(
            name="grape_plate",
            language=GRAPE_PLATE,
            sources=(PICK_GRAPE,),
            n_episodes=40,
            holdout=0,
            notes=(
                "Every demo of the grape session, all trained on (as milk_plate), recorded in the "
                "daylight the robot is tested in. The front camera is masked as for milk_plate."
            ),
        ),
        PiperTask(
            name="grape_plate_crop",
            language=GRAPE_PLATE,
            sources=(PICK_GRAPE,),
            n_episodes=40,
            holdout=0,
            notes=(
                "grape_plate with the front camera also cut to the table the user outlined: "
                "outside it is black and the policy image is its bounding box."
            ),
            embodiment="agilex_piper_crop",
        ),
        # At 128 x 128 a patch covers about 100 x 70 mm of table, more than the grape.
        *(
            task
            for size in (224, 336)
            for task in (
                _sized_crop("grape_plate", GRAPE_PLATE, (PICK_GRAPE,), 40, size),
                _sized_crop("milk_plate", MILK_PLATE, (PICK_MILK,), 40, size),
            )
        ),
        # The new demos alone, and with the old ones, 5 of the new held out either way.
        *(
            task
            for size in (336, 448)
            for task in (
                _sized_crop("grape_v2", GRAPE_PLATE, (PICK_GRAPE_V2,), 50, size, holdout=5),
                _sized_crop("grape_all", GRAPE_PLATE, (PICK_GRAPE, PICK_GRAPE_V2), 90, size, holdout=5),
            )
        ),
        # grape_all with the wait at home before the reach dropped from every demo.
        _sized_crop("grape_all_trim", GRAPE_PLATE, (PICK_GRAPE, PICK_GRAPE_V2), 90, 336, holdout=5,
                    trim_start_rad=TRIM_START_RAD, notes="Each demo starts as the reach begins."),
        # The second table at 336 px, the whole masked frame (no crop), every demo trained on: the user's
        # choice of 23 Nov, so the offline check measures fit only. As recorded, and with the wait at home
        # trimmed as grape_all_trim.
        # Trimmed at the end too (the hold at home before saving), or only there; and each variant with
        # 10 demos held out (NEW_GRAPE_HO10) to rank them on unseen scenes (24 Nov).
        *(
            PiperTask(
                name=f"{name}{suffix}",
                language=PURPLE_GRAPE_PLATE,
                sources=(source,),
                n_episodes=90,
                holdout=holdout,
                notes="The second table's view at 336 x 336, masked where the operator and the leader arm are."
                      + notes + (" 10 demos held out to rank variants on unseen scenes." if holdout else ""),
                embodiment="agilex_piper_table2_336",
                trim_start_rad=trim,
                trim_end_rad=trim_end,
            )
            for name, trim, trim_end, notes in (
                ("new_grape", None, None, ""),
                ("new_grape_trim", TRIM_START_RAD, None, " Each demo starts as the reach begins."),
                ("new_grape_trimend", None, TRIM_END_RAD, " Each demo ends as the arm reaches home."),
                ("new_grape_trim2", TRIM_START_RAD, TRIM_END_RAD,
                 " Each demo starts as the reach begins and ends as the arm reaches home."),
            )
            for suffix, source, holdout in (("_336", NEW_GRAPE, 0), ("_ho10_336", NEW_GRAPE_HO10, 10))
        ),
        # new_grape (both trims) with the 27 Nov targeted demos. The held-out variant keeps new_grape's ten held
        # out (they come last in the cache), so its checks score the same scenes as new_grape_trim2_ho10_336; the
        # other trains on everything but new_grape_2's episode 31, for real use, its checks measuring fit only.
        *(
            PiperTask(
                name=name,
                language=PURPLE_GRAPE_PLATE,
                sources=sources,
                n_episodes=n,
                holdout=holdout,
                notes="new_grape and new_grape_2 at 336 x 336, masked where the operator and the leader arm are."
                      " Each demo starts as the reach begins and ends as the arm reaches home." + notes,
                embodiment="agilex_piper_table2_336",
                trim_start_rad=TRIM_START_RAD,
                trim_end_rad=TRIM_END_RAD,
            )
            for name, sources, n, holdout, notes in (
                ("new_grape_plus_trim2_ho10_336", (NEW_GRAPE_HO10, NEW_GRAPE_2), 90 + 34, 10,
                 " new_grape's 10 held-out demos held out; new_grape_2's 2, 17, 22, 31, 36 left out."),
                ("new_grape_plus_trim2_336", (NEW_GRAPE, NEW_GRAPE_2_ALL), 90 + 38, 0,
                 " Nothing held out; new_grape_2's 31 left out."),
            )
        ),
        # The carrot task with new_grape's recipe (both trims, 336 px, the table2 mask), 10 demos held out. Trained alone,
        # and as the second task after the grape model (configs/curriculum/piper_grape_carrot.yaml).
        PiperTask(
            name="carrot_pot_trim2_ho10_336",
            language=CARROT_POT_LANG,
            sources=(CARROT_POT,),
            n_episodes=113,
            holdout=10,
            notes="carrot_pot at 336 x 336 on the second table, masked where the operator and the leader arm are. Each "
                  "demo starts as the reach begins and ends as the arm reaches home. 10 demos held out (every 11th "
                  "from 5) for unseen scenes; episode 83 left out (its videos hold 28 frames more than its rows).",
            embodiment="agilex_piper_table2_336",
            trim_start_rad=TRIM_START_RAD,
            trim_end_rad=TRIM_END_RAD,
        ),
        # The third task with the same recipe, 10 demos held out. Trained alone, and as the third task after grape and
        # carrot (configs/curriculum/piper_grape_carrot_sausage.yaml).
        PiperTask(
            name="sausage_pan_lid_trim2_ho10_336",
            language=SAUSAGE_PAN_LID_LANG,
            sources=(SAUSAGE_PAN_LID,),
            n_episodes=119,
            holdout=10,
            notes="sausage_pan_lid at 336 x 336 on the second table, masked where the operator and the leader arm are. "
                  "Each demo starts as the reach begins and ends as the arm reaches home. 10 demos held out for unseen "
                  "scenes: demos whose frames show the operator's hand past the mask (never trained on), the 5 farthest "
                  "right of 15 left out; 2 left out for a wrong end. All 109 clean demos train.",
            embodiment="agilex_piper_table2_336",
            trim_start_rad=TRIM_START_RAD,
            trim_end_rad=TRIM_END_RAD,
        ),
        # The fourth task with the same recipe, 10 demos held out. Trained alone, and as the fourth task after grape,
        # carrot and sausage (configs/curriculum/piper_grape_carrot_sausage_push.yaml).
        PiperTask(
            name="push_pot_trim2_ho10_336",
            language=PUSH_POT_LANG,
            sources=(PUSH_POT,),
            n_episodes=119,
            holdout=10,
            notes="push_pot at 336 x 336 on the second table, masked where the operator and the leader arm are. Each "
                  "demo starts as the reach begins and ends as the arm reaches home (a hand or head after that is "
                  "dropped with the hold). 10 demos held out (every 11th from 5, 49 dropped) for unseen scenes; episode "
                  "49 left out (cut off mid-push). 109 demos train.",
            embodiment="agilex_piper_table2_336",
            trim_start_rad=TRIM_START_RAD,
            trim_end_rad=TRIM_END_RAD,
        ),
        # The fifth task with the same recipe, 10 demos held out. Trained alone; as the fourth task after grape, carrot
        # and sausage (configs/curriculum/piper_grape_carrot_sausage_potstove.yaml); and first, before sausage, carrot
        # and grape (configs/curriculum/piper_potstove_sausage_carrot_grape.yaml).
        PiperTask(
            name="pot_stove_trim2_ho10_336",
            language=POT_STOVE_LANG,
            sources=(POT_STOVE,),
            n_episodes=119,
            holdout=10,
            notes="pot_stove at 336 x 336 on the second table, masked where the operator and the leader arm are. Each "
                  "demo starts as the reach begins and ends as the arm reaches home (a hand or head after that is "
                  "dropped with the hold). 10 demos held out (every 11th from 5, the first ten) for unseen scenes; "
                  "episode 109 left out (hand past the mask while the arm moves). 109 demos train.",
            embodiment="agilex_piper_table2_336",
            trim_start_rad=TRIM_START_RAD,
            trim_end_rad=TRIM_END_RAD,
        ),
    )
}


def get_task(name: str) -> PiperTask:
    if name not in TASKS:
        raise ValueError(f"{SUITE} has no task named {name!r}. Available: {list(TASKS)}")
    return TASKS[name]


def raw_root() -> Path:
    """Where the robot PC's recordings are copied: ``$FLOWCL_PIPER_RAW`` or ``~/piper_datasets``."""
    env = os.environ.get("FLOWCL_PIPER_RAW")
    return Path(env) if env else Path.home() / "piper_datasets"


def piper_root(dataset_dir: Path | None = None) -> Path:
    """``datasets/piper`` in the checkout, or ``$FLOWCL_PIPER_DIR``, or ``dataset_dir``."""
    if dataset_dir is not None:
        return Path(dataset_dir)
    env = os.environ.get("FLOWCL_PIPER_DIR")
    return Path(env) if env else repo_root() / "datasets" / "piper"


def cache_path(name: str, dataset_dir: Path | None = None) -> Path:
    return piper_root(dataset_dir) / "cache" / f"{name}.h5"
