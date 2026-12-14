"""AgileX Piper adapter: LeRobot v3.0 episode/frame mapping, exclusions, cache checks."""

from __future__ import annotations

import dataclasses
import json

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from flowcl.data.config import load_embodiment_spec
from flowcl.data.piper_adapter import (
    CAMERA_KEYS,
    _trimmed,
    build_cache,
    iter_cache_episodes,
    read_source,
    source_fingerprint,
    start_of_motion,
    verify_cache,
)
from flowcl.data.piper_tasks import PiperSource, PiperTask, get_task
from flowcl.data.tasks import TaskRef, load_task_episodes, suite_task_names

# Episodes 0 and 1 share file 0; episode 2 is alone in file 1 (LeRobot v3 layout).
LENGTHS = [4, 3, 5]
FILES = [0, 0, 1]
LEVEL_STEP = 20  # frame of global row i is a uniform gray of i * LEVEL_STEP


@pytest.fixture(scope="module")
def spec():
    return load_embodiment_spec("agilex_piper")


def _write_video(path, levels):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (640, 480))
    for level in levels:
        writer.write(np.full((480, 640, 3), level, np.uint8))
    writer.release()


def write_dataset(root, lengths=LENGTHS, files=FILES, drop_last_frame=False):
    """A tiny LeRobot v3.0 folder: state = row index, action = row index + 0.5."""
    info = {
        "codebase_version": "v3.0", "fps": 15, "total_episodes": len(lengths),
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"shape": [7]}, "action": {"shape": [7]},
            **{key: {"shape": [480, 640, 3]} for key in CAMERA_KEYS.values()},
        },
    }
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    pq.write_table(pa.table({"task_index": [0], "__index_level_0__": ["pick the toy"]}),
                   root / "meta" / "tasks.parquet")
    starts = np.cumsum([0, *lengths])
    rows, metas, offsets = [], [], {}
    for e, (n, file) in enumerate(zip(lengths, files)):
        first = offsets.get(file, 0)
        offsets[file] = first + n
        meta = {"episode_index": e, "length": n, "dataset_from_index": int(starts[e]),
                "dataset_to_index": int(starts[e + 1])}
        for key in CAMERA_KEYS.values():
            meta.update({f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": file,
                         f"videos/{key}/from_timestamp": first / 15.0,
                         f"videos/{key}/to_timestamp": (first + n) / 15.0})
        metas.append(meta)
        for t in range(n):
            i = int(starts[e]) + t
            rows.append({"observation.state": [float(i)] * 7, "action": [i + 0.5] * 7,
                         "timestamp": t / 15.0, "frame_index": t, "episode_index": e,
                         "index": i, "task_index": 0, "file": file})
    pq.write_table(pa.Table.from_pylist(metas), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    for file in sorted(set(files)):
        part = [r for r in rows if r["file"] == file]
        path = root / "data" / "chunk-000" / f"file-{file:03d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist([{k: v for k, v in r.items() if k != "file"} for r in part]), path)
        levels = [r["index"] * LEVEL_STEP for r in part]
        if drop_last_frame and file == max(files):
            levels = levels[:-1]
        for key in CAMERA_KEYS.values():
            _write_video(root / "videos" / key / "chunk-000" / f"file-{file:03d}.mp4", levels)
    return root


def toy_task(raw_root, exclude=(), holdout=1, language="put the toy away"):
    folder = raw_root / "toy"
    n = len(LENGTHS) - len(exclude)
    return PiperTask(name="toy", language=language,
                     sources=(PiperSource("toy", source_fingerprint(folder), tuple(exclude)),),
                     n_episodes=n, holdout=holdout)


def level(frame):
    """The gray level of a policy frame, read away from the masked corner."""
    return int(round(float(frame[-20:, -20:].mean()) / LEVEL_STEP))


def test_frames_follow_their_episode_across_shared_files(tmp_path, spec):
    write_dataset(tmp_path / "toy")
    episodes = list(read_source(tmp_path / "toy", spec))
    assert [e["raw_episode_index"] for e in episodes] == [0, 1, 2]
    for ep, n, start in zip(episodes, LENGTHS, np.cumsum([0, *LENGTHS])):
        rows = np.arange(start, start + n)
        np.testing.assert_array_equal(ep["state"][:, 0], rows)
        np.testing.assert_array_equal(ep["action"][:, 0], rows + 0.5)
        for cam in spec.cameras:
            assert ep["images"][cam].shape == (n, 128, 128, 3)
            assert [level(f) for f in ep["images"][cam]] == rows.tolist()
        # the front mask blacks out the top-left corner; the wrist camera has none
        assert ep["images"]["front"][-1, 0, 0].max() == 0
        assert ep["images"]["wrist"][-1, 0, 0].max() > 0


def test_exclusions_skip_episodes(tmp_path, spec):
    write_dataset(tmp_path / "toy")
    kept = [e["raw_episode_index"] for e in read_source(tmp_path / "toy", spec, exclude=(1,))]
    assert kept == [0, 2]
    with pytest.raises(ValueError, match="do not exist"):
        list(read_source(tmp_path / "toy", spec, exclude=(7,)))


def test_video_short_of_rows_fails(tmp_path, spec):
    write_dataset(tmp_path / "toy", drop_last_frame=True)
    with pytest.raises(ValueError, match="video frames"):
        list(read_source(tmp_path / "toy", spec))


def test_cache_round_trip_and_checks(tmp_path, spec):
    write_dataset(tmp_path / "toy")
    task = toy_task(tmp_path, exclude=(0,))
    cache = tmp_path / "cache" / "toy.h5"
    summary = build_cache(task, tmp_path, cache, spec)
    assert summary["n_episodes"] == 2 and summary["frames"] == 8
    assert summary["raw_labels"] == {"toy": ["pick the toy"]}
    verify_cache(cache, task, n_demos=1)
    with pytest.raises(ValueError, match="held out"):
        verify_cache(cache, task, n_demos=2)
    with pytest.raises(ValueError, match="language"):
        verify_cache(cache, dataclasses.replace(task, language="other"))
    episodes = list(iter_cache_episodes(cache, spec))
    assert [e.meta["raw_episode_index"] for e in episodes] == [1, 2]
    assert episodes[0].language == "put the toy away" and episodes[0].task_id == "piper/toy"
    assert [level(f) for f in episodes[1].images["wrist"]] == list(range(7, 12))
    # a spec whose mask differs from the cache's must not read it
    obs = dataclasses.replace(spec.observation, image_masks=(("front", (((0, 0), (10, 0), (0, 10)),)),))
    with pytest.raises(ValueError, match="masks"):
        list(iter_cache_episodes(cache, dataclasses.replace(spec, observation=obs)))


def test_cache_episodes_carry_demo_idx_so_replay_can_buffer_them(tmp_path, spec):
    from flowcl.data.dataset import ChunkedActionDataset
    from flowcl.data.stats import compute_stats
    from flowcl.methods.base import TaskContext
    from flowcl.methods.replay import Replay

    write_dataset(tmp_path / "toy")
    task = toy_task(tmp_path, exclude=(0,))
    cache = tmp_path / "cache" / "toy.h5"
    build_cache(task, tmp_path, cache, spec)
    episodes = list(iter_cache_episodes(cache, spec))
    assert [e.meta["demo_idx"] for e in episodes] == [0, 1]           # the cache position: training demos first
    assert [e.meta["raw_episode_index"] for e in episodes] == [1, 2]
    train = list(iter_cache_episodes(cache, spec, n_demos=1))
    stats = compute_stats(train, embodiment=spec.name, task_id="piper/toy")
    context = TaskContext(task_key="piper/toy", dataset=ChunkedActionDataset(train, spec, stats), device="cpu",
                          seed_namespace_run_id="ns", batch_size=2)
    replay = Replay(buffer_fraction=1.0)
    replay.on_task_end(None, 0, context=context)
    assert replay.state_dict()["buffer"]["piper/toy"]["demo_idx"] == [0]


def test_build_refuses_a_changed_folder(tmp_path, spec):
    write_dataset(tmp_path / "toy")
    task = toy_task(tmp_path)
    (tmp_path / "toy" / "meta" / "stats.json").write_text("{}")  # the folder changed
    with pytest.raises(ValueError, match="fingerprint"):
        build_cache(task, tmp_path, tmp_path / "cache" / "toy.h5", spec)


def test_taskref_dispatches_the_piper_suite(tmp_path, spec, monkeypatch):
    assert "sausage_pot_lid" in suite_task_names("piper")
    ref = TaskRef.from_key("piper/sausage_pot_lid")
    assert ref.language == "put the sausage in the pot and cover it with the lid"
    with pytest.raises(FileNotFoundError, match="prepare_piper"):
        ref.demo_path(tmp_path)

    import flowcl.data.piper_tasks as piper_tasks

    write_dataset(tmp_path / "raw" / "toy")
    task = toy_task(tmp_path / "raw", holdout=1)
    monkeypatch.setitem(piper_tasks.TASKS, "toy", task)
    build_cache(task, tmp_path / "raw", piper_tasks.cache_path("toy", tmp_path), spec)
    toy = TaskRef.from_key("piper/toy")
    toy.assert_consistent(tmp_path)
    # n_demos=None means the training demos only: the held-out episode is never loaded
    episodes = load_task_episodes(toy, spec, dataset_dir=tmp_path)
    assert [e.meta["raw_episode_index"] for e in episodes] == [0, 1]
    with pytest.raises(ValueError, match="held out"):
        load_task_episodes(toy, spec, n_demos=3, dataset_dir=tmp_path)


def test_named_episodes_go_last_in_the_cache(tmp_path, spec):
    write_dataset(tmp_path / "raw" / "toy")
    folder = tmp_path / "raw" / "toy"
    src = PiperSource("toy", source_fingerprint(folder), held_out=(0,))
    task = PiperTask(name="toy", language="put the toy away", sources=(src,), n_episodes=len(LENGTHS), holdout=1)
    build_cache(task, tmp_path / "raw", tmp_path / "toy.h5", spec)
    with h5py.File(tmp_path / "toy.h5") as f:
        order = [f["episodes"][k].attrs["raw_episode_index"] for k in sorted(f["episodes"])]
        assert "held_out" in f.attrs["sources"]
    assert order == [*range(1, len(LENGTHS)), 0]


def test_the_wait_at_home_is_trimmed_to_one_frame_before_the_reach():
    action = np.zeros((20, 7), np.float32)
    action[:6, 1] = [0, 0.004, -0.003, 0.002, 0, 0.005]   # jitter at rest, under the threshold
    action[6:, 1] = 0.02 * np.arange(1, 15)                 # the reach from frame 6
    action[3:, 6] = 0.03                                     # the gripper alone does not count
    assert start_of_motion(action, 0.01) == 5
    assert start_of_motion(np.zeros((5, 7)), 0.01) == 0     # never moves: nothing dropped
    action[1, 0] = 0.5
    assert start_of_motion(action, 0.01) == 0               # moves at once: nothing dropped
    ep = {"raw_episode_index": 3, "action": np.arange(20.0)[:, None] * np.ones(7), "state": np.zeros((20, 7)),
          "timestamp": np.arange(20) / 15, "images": {"front": np.zeros((20, 4, 4, 3), np.uint8)}}
    ep["action"][:8] = 0.0
    out = _trimmed(ep, 0.01)
    assert out["trimmed_frames"] == 7 and len(out["action"]) == len(out["state"]) == len(out["images"]["front"]) == 13
    assert out["timestamp"][0] == pytest.approx(7 / 15)


def test_a_trimmed_cache_records_its_threshold(tmp_path, spec):
    write_dataset(tmp_path / "raw" / "toy")
    task = dataclasses.replace(toy_task(tmp_path / "raw"), trim_start_rad=0.01)
    summary = build_cache(task, tmp_path / "raw", tmp_path / "toy.h5", spec)
    assert summary["trimmed_frames"] == 0                   # the toy actions move from the first frame
    with h5py.File(tmp_path / "toy.h5") as f:
        assert f.attrs["trim_start_rad"] == 0.01
        assert all(f["episodes"][k].attrs["trimmed_frames"] == 0 for k in f["episodes"])
    verify_cache(tmp_path / "toy.h5", task)
    with pytest.raises(ValueError, match="trim_start_rad"):
        verify_cache(tmp_path / "toy.h5", dataclasses.replace(task, trim_start_rad=None))
    assert get_task("grape_all_trim_crop336").trim_start_rad == 0.01
    assert get_task("grape_all_crop336").trim_start_rad is None


def test_the_hold_at_home_is_trimmed_to_one_frame_after_the_last_motion():
    from flowcl.data.piper_adapter import end_of_motion

    action = np.zeros((12, 7))
    action[2:8, 0] = np.linspace(0.1, 0.6, 6)                 # moves on frames 2-7, back to 0 from 8 on
    action[8:, 0] = 0.0
    assert end_of_motion(action, 0.01) == 9                    # frame 7 is the last that moves; keep 8
    assert end_of_motion(np.zeros((5, 7)), 0.01) == 5          # never moves: nothing dropped
    held = np.zeros((6, 7))
    held[:, 1] = np.linspace(0.5, 0.0, 6)                      # moves until the very end
    assert end_of_motion(held, 0.01) == 6
    ep = {"raw_episode_index": 0, "action": action, "state": action.copy(), "timestamp": np.arange(12.0),
          "images": {"front": np.zeros((12, 2, 2, 3), np.uint8)}}
    both = _trimmed(ep, 0.01, 0.01)
    assert (both["trimmed_frames"], both["trimmed_end_frames"]) == (1, 3)
    assert len(both["action"]) == len(both["images"]["front"]) == 8
    end_only = _trimmed(ep, None, 0.01)
    assert (end_only["trimmed_frames"], len(end_only["action"])) == (0, 9)


def test_an_end_trimmed_cache_records_its_threshold(tmp_path, spec):
    write_dataset(tmp_path / "raw" / "toy")
    task = dataclasses.replace(toy_task(tmp_path / "raw"), trim_end_rad=0.01)
    build_cache(task, tmp_path / "raw", tmp_path / "toy.h5", spec)
    with h5py.File(tmp_path / "toy.h5", "r") as f:
        assert f.attrs["trim_end_rad"] == 0.01 and "trim_start_rad" not in f.attrs
    verify_cache(tmp_path / "toy.h5", task)
    with pytest.raises(ValueError, match="trim_end_rad"):
        verify_cache(tmp_path / "toy.h5", dataclasses.replace(task, trim_end_rad=None))


def test_new_grape_trim_variants_and_the_held_out_ten():
    held = (3, 7, 16, 23, 28, 34, 64, 69, 70, 73)
    for name, start, end in (("new_grape", None, None), ("new_grape_trim", 0.01, None),
                             ("new_grape_trimend", None, 0.01), ("new_grape_trim2", 0.01, 0.01)):
        full, ho = get_task(f"{name}_336"), get_task(f"{name}_ho10_336")
        assert (full.trim_start_rad, full.trim_end_rad, full.holdout) == (start, end, 0)
        assert (ho.trim_start_rad, ho.trim_end_rad, ho.holdout, ho.n_train) == (start, end, 10, 80)
        assert ho.sources[0].held_out == held and ho.sources[0].sha256 == full.sources[0].sha256


def test_new_grape_plus_keeps_the_held_out_ten_and_leaves_out_the_close_and_rim_demos():
    ho, full = get_task("new_grape_plus_trim2_ho10_336"), get_task("new_grape_plus_trim2_336")
    base = get_task("new_grape_trim2_ho10_336")
    assert ho.sources[0] == base.sources[0] and ho.sources[1].folder == "new_grape_2"
    assert (ho.n_episodes, ho.holdout, ho.n_train) == (124, 10, 114)
    assert ho.sources[1].exclude == (2, 17, 22, 31, 36) and not ho.sources[1].held_out
    assert (full.n_episodes, full.holdout) == (128, 0) and full.sources[1].exclude == (31,)
    assert not full.sources[0].held_out and full.sources[0].sha256 == base.sources[0].sha256
    for task in (ho, full):
        assert (task.trim_start_rad, task.trim_end_rad) == (base.trim_start_rad, base.trim_end_rad)
        assert (task.embodiment, task.language) == (base.embodiment, base.language)
        assert task.sources[1].sha256 == "3570e57c2afbbd3c51e39810e69b67b552158c71f2675003c2ec6457f8e9fe7c"


def test_a_task_with_nothing_held_out_trains_on_every_episode(tmp_path, spec, monkeypatch):
    import flowcl.data.piper_tasks as piper_tasks
    from flowcl.deploy.piper_server import training_summary

    root = write_dataset(tmp_path / "raw" / "toy")
    # the operator retyped the label mid-session: two recorded tasks, listed out of order
    pq.write_table(pa.table({"task_index": [1, 0], "__index_level_0__": ["pick up the toy", "pick the toy"]}),
                   root / "meta" / "tasks.parquet")
    task = toy_task(tmp_path / "raw", holdout=0)
    monkeypatch.setitem(piper_tasks.TASKS, "toy", task)
    summary = build_cache(task, tmp_path / "raw", piper_tasks.cache_path("toy", tmp_path), spec)
    assert summary["raw_labels"] == {"toy": ["pick the toy", "pick up the toy"]}
    episodes = load_task_episodes(TaskRef.from_key("piper/toy"), spec, dataset_dir=tmp_path)
    assert [e.meta["raw_episode_index"] for e in episodes] == [0, 1, 2]
    assert all(e.language == "put the toy away" for e in episodes)
    meta = training_summary(task, dataset_dir=tmp_path)
    assert meta["n_demos"] == 3 and meta["held_out"] == []


def test_every_registered_task_names_a_loadable_embodiment():
    import flowcl.data.piper_tasks as piper_tasks

    for task in piper_tasks.TASKS.values():
        assert load_embodiment_spec(task.embodiment).d_action == 7
    # the mask ablation: the same recordings and instruction, only the camera treatment differs
    masked, unmasked = piper_tasks.get_task("milk_plate"), piper_tasks.get_task("milk_plate_unmasked")
    assert dataclasses.replace(unmasked, name=masked.name, notes=masked.notes, embodiment=masked.embodiment) == masked
    assert load_embodiment_spec(masked.embodiment).observation.masks_for("front")
    assert not load_embodiment_spec(unmasked.embodiment).observation.image_masks


@pytest.mark.parametrize("size", [224, 336])
def test_a_larger_crop_changes_only_the_input_size(size):
    base = load_embodiment_spec("agilex_piper_crop")
    sized = load_embodiment_spec(f"agilex_piper_crop{size}")
    assert sized.observation.image_size == (size, size)
    assert dataclasses.replace(sized.observation, image_size=base.observation.image_size) == base.observation
    assert sized.action == base.action
    for name in ("grape_plate", "milk_plate"):
        task = get_task(f"{name}_crop{size}")
        assert (task.embodiment, task.n_episodes, task.holdout) == (sized.name, 40, 0)


def test_the_second_table_changes_only_the_front_camera_treatment():
    old, new = load_embodiment_spec("agilex_piper_crop336"), load_embodiment_spec("agilex_piper_table2_336")
    assert new.action == old.action
    assert new.observation.image_size == (336, 336)
    assert not new.observation.crop_for("front")
    assert new.observation.masks_for("front") and new.observation.masks_for("front") != old.observation.masks_for("front")
    assert dataclasses.replace(new.observation, image_masks=old.observation.image_masks,
                               image_crops=old.observation.image_crops) == old.observation
    plain, trim = get_task("new_grape_336"), get_task("new_grape_trim_336")
    assert (plain.embodiment, plain.n_episodes, plain.holdout, plain.trim_start_rad) == (new.name, 90, 0, None)
    assert dataclasses.replace(trim, name=plain.name, notes=plain.notes, trim_start_rad=None) == plain
    assert trim.trim_start_rad == 0.01


def test_an_unmasked_cache_keeps_the_corner_and_loads_only_unmasked(tmp_path, spec):
    unmasked = load_embodiment_spec("agilex_piper_unmasked")
    write_dataset(tmp_path / "toy")
    task = toy_task(tmp_path, holdout=0)
    build_cache(task, tmp_path, tmp_path / "masked.h5", spec)
    build_cache(task, tmp_path, tmp_path / "unmasked.h5", unmasked)
    corner = (slice(0, 10), slice(0, 10))
    masked_frame = next(iter_cache_episodes(tmp_path / "masked.h5", spec)).images["front"][2]
    plain_frame = next(iter_cache_episodes(tmp_path / "unmasked.h5", unmasked)).images["front"][2]
    assert masked_frame[corner].max() == 0 and level(plain_frame[corner]) == 2
    # a run of the wrong embodiment must not read either cache
    with pytest.raises(ValueError, match="masks"):
        list(iter_cache_episodes(tmp_path / "unmasked.h5", spec))
    with pytest.raises(ValueError, match="masks"):
        list(iter_cache_episodes(tmp_path / "masked.h5", unmasked))


def test_a_cropped_cache_loads_only_under_its_embodiment(tmp_path, spec):
    cropped = load_embodiment_spec("agilex_piper_crop")
    import flowcl.data.piper_tasks as piper_tasks

    plain, crop = piper_tasks.get_task("grape_plate"), piper_tasks.get_task("grape_plate_crop")
    assert dataclasses.replace(crop, name=plain.name, notes=plain.notes, embodiment=plain.embodiment) == plain
    assert cropped.observation.masks_for("front") == spec.observation.masks_for("front")
    write_dataset(tmp_path / "toy")
    task = toy_task(tmp_path, holdout=0)
    build_cache(task, tmp_path, tmp_path / "masked.h5", spec)
    build_cache(task, tmp_path, tmp_path / "cropped.h5", cropped)
    a = next(iter_cache_episodes(tmp_path / "masked.h5", spec)).images["front"][2]
    b = next(iter_cache_episodes(tmp_path / "cropped.h5", cropped)).images["front"][2]
    assert a.shape == b.shape and not np.array_equal(a, b)
    with pytest.raises(ValueError, match="masks"):
        list(iter_cache_episodes(tmp_path / "cropped.h5", spec))
    with pytest.raises(ValueError, match="masks"):
        list(iter_cache_episodes(tmp_path / "masked.h5", cropped))


def test_carrot_pot_holds_out_every_11th_and_leaves_out_episode_83():
    carrot, grape = get_task("carrot_pot_trim2_ho10_336"), get_task("new_grape_plus_trim2_ho10_336")
    source = carrot.sources[0]
    assert source.folder == "carrot_pot" and source.exclude == (83,)
    assert source.held_out == tuple(range(5, 114, 11)) == (5, 16, 27, 38, 49, 60, 71, 82, 93, 104)
    assert source.sha256 == "927e9fdddb4abfa0e5d09d5f465b7f2451beebd7f664a5a28269bfbb3a330879"
    assert (carrot.n_episodes, carrot.holdout, carrot.n_train) == (113, 10, 103)
    assert carrot.language == "pick up the carrot and put it in the pot"
    assert (carrot.embodiment, carrot.trim_start_rad, carrot.trim_end_rad) == (
        grape.embodiment, grape.trim_start_rad, grape.trim_end_rad)


def test_an_excluded_episode_may_have_a_video_span_that_does_not_hold_its_rows(tmp_path):
    from flowcl.data.piper_adapter import video_spans

    key = f"videos/{CAMERA_KEYS['front']}"
    info = {"video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}

    def meta(e, length, first, n_video):
        return {"episode_index": e, "length": length, f"{key}/chunk_index": 0, f"{key}/file_index": 0,
                f"{key}/from_timestamp": first / 15, f"{key}/to_timestamp": (first + n_video) / 15}

    episodes = [meta(0, 4, 0, 4), meta(1, 3, 4, 5), meta(2, 2, 9, 2)]  # episode 1: 3 rows, 5 video frames
    with pytest.raises(ValueError, match="episode 1: video span"):
        video_spans(episodes, "front", tmp_path, info)
    spans = video_spans(episodes, "front", tmp_path, info, skip=frozenset({1}))
    assert list(spans.values()) == [[(0, 0, 4), (1, 4, 5), (2, 9, 2)]]
    with pytest.raises(ValueError, match="episode 1: video span"):  # skipping another episode does not help
        video_spans(episodes, "front", tmp_path, info, skip=frozenset({2}))
