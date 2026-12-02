"""A grid GIF of Piper rollouts for the README: each run's front frames on a shared clock, played faster than real time.

The frames are the ones PiperStudio logged at each policy request (every 8 ticks at 15 Hz, 0.53 s apart), so the
clip is a time-lapse of what the policy saw, not a video. The front camera's policy mask is filled black, as in
training (flowcl/data/images.py), which also hides the desk and the operator beside the table.

    uv run python scripts/hw/piper_demo_gif.py --runs DIR [DIR ...] --labels "scene 1" ... \
        --title "..." --out docs/assets/piper_demo.gif [--speed 4] [--tile 320 240] [--every 2]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def run_frames(run: Path) -> tuple[list[tuple[float, Path]], list]:
    """(time from the run's start, front frame) per logged request, and the front mask polygons."""
    meta = json.loads((run / "meta.json").read_text())
    reqs = [json.loads(line) for line in (run / "inferences.jsonl").open()]
    frames = [(r["t_obs"], run / "frames" / f"{r['seq']}_front.jpg") for r in reqs]
    frames = [(t, p) for t, p in frames if p.exists()]
    return sorted(frames), meta["server_metadata"].get("image_masks", {}).get("front", [])


def text(img: np.ndarray, s: str, org: tuple[int, int], scale: float = 0.55) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


GREEN, RED = (60, 170, 40), (50, 50, 210)  # BGR


def tag(img: np.ndarray, s: str, ok: bool) -> None:
    """The outcome badge in the tile's lower left, with a border of the same colour around the tile."""
    colour = GREEN if ok else RED
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), colour, 4)
    (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    x0, y1 = 8, h - 8
    mark = 18  # room for the check mark or cross
    cv2.rectangle(img, (x0, y1 - th - 12), (x0 + mark + tw + 14, y1), colour, -1)
    cx, cy = x0 + 6, y1 - th // 2 - 6
    if ok:
        cv2.polylines(img, [np.array([[cx, cy], [cx + 4, cy + 5], [cx + 12, cy - 6]], np.int32)], False,
                      (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.line(img, (cx + 1, cy - 5), (cx + 11, cy + 5), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(img, (cx + 1, cy + 5), (cx + 11, cy - 5), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, s, (x0 + mark + 6, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--speed", type=float, default=4.0, help="playback speed against real time")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--tile", nargs=2, type=int, default=(320, 240))
    ap.add_argument("--hold-s", type=float, default=2.0, help="seconds (playback) on the last frame")
    ap.add_argument("--every", type=int, default=1,
                    help="show every Nth logged request (2 halves the frames and the file; the speed is kept)")
    ap.add_argument("--end-labels", nargs="+", default=None,
                    help="per run, shown from the run's last frame on (the outcome, e.g. 'placed')")
    ap.add_argument("--outcomes", nargs="+", choices=("success", "fail"), default=None,
                    help="per run: draws the end label as a green (success) or red (fail) tag with a tile border")
    args = ap.parse_args()
    assert len(args.runs) == len(args.labels)
    assert args.end_labels is None or len(args.end_labels) == len(args.runs)
    assert args.outcomes is None or (args.end_labels and len(args.outcomes) == len(args.runs))

    w, h = args.tile
    runs = [run_frames(r) for r in args.runs]
    step = args.every * min(np.median(np.diff([t for t, _ in fr])) for fr, _ in runs)  # one (or N) logged requests
    fps = args.speed / step
    end = max(fr[-1][0] for fr, _ in runs)
    n = int(np.ceil(end / step)) + 1 + int(round(args.hold_s * fps))
    rows = int(np.ceil(len(runs) / args.cols))
    head = 30 if args.title else 0

    with tempfile.TemporaryDirectory() as tmp:
        for k in range(n):
            t = k * step
            canvas = np.zeros((head + rows * h, args.cols * w, 3), np.uint8)
            for i, ((frames, polys), label) in enumerate(zip(runs, args.labels)):
                path = ([p for tt, p in frames if tt <= t + 1e-3] or [frames[0][1]])[-1]
                img = cv2.imread(str(path))
                if polys:
                    cv2.fillPoly(img, [np.asarray(p, np.int32) for p in polys], (0, 0, 0))
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                text(img, label, (8, 20))
                text(img, f"{min(t, frames[-1][0]):4.1f} s", (w - 62, h - 10), 0.5)
                if args.end_labels and t >= frames[-1][0]:
                    if args.outcomes:
                        tag(img, args.end_labels[i], args.outcomes[i] == "success")
                    else:
                        text(img, args.end_labels[i], (8, h - 10), 0.5)
                r, c = divmod(i, args.cols)
                canvas[head + r * h: head + (r + 1) * h, c * w:(c + 1) * w] = img
            if args.title:
                text(canvas, args.title, (8, 21), 0.6)
            cv2.imwrite(f"{tmp}/{k:04d}.png", canvas)
        pattern = f"{tmp}/%04d.png"
        palette = f"{tmp}/palette.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps}", "-i", pattern,
                        "-vf", "palettegen=max_colors=128:stats_mode=full", palette], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps}", "-i", pattern, "-i", palette,
                        "-lavfi", "paletteuse=dither=none:diff_mode=rectangle", "-loop", "0",
                        str(args.out)], check=True)
    print(f"{args.out}: {n} frames at {fps:.2f} fps ({args.speed:g}x), "
          f"{args.out.stat().st_size / 1e6:.1f} MB, {canvas.shape[1]}x{canvas.shape[0]}")


if __name__ == "__main__":
    main()
