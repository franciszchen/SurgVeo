#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract one frame per second from generated surgical videos.

Each 8-second generation is sampled at t = 0, 1, ..., 8 s, giving 9 frames that
surgeons compare side by side against the corresponding real video frames.

Output directories are derived from the video filename, so the baseline and
stage-aware generations of the same sample never overwrite each other:

    video_Wan-2.2-I2V-A14B_baseline.mp4
        -> video_Wan-2.2-I2V-A14B_baseline_frames/000_AI.jpg ... 008_AI.jpg

Frame indices are computed as round(i * fps), which avoids the drift that
accumulates with non-integer frame rates. At 16 fps over 129 frames this selects
frames 0, 16, 32, 48, 64, 80, 96, 112, 128.

Usage:
    python extract_frames.py /path/to/surgveo/data
    python extract_frames.py /path/to/surgveo/data --pattern "video_Wan-*.mp4" --force
"""

import argparse
import os
import sys
from pathlib import Path

import cv2

N_FRAMES = 9
TARGET_SECONDS = 8
JPEG_QUALITY = 95
DEFAULT_DATA_ROOT = os.environ.get("SURGVEO_DATA_ROOT", "./data")


def read_frame_at(cap, idx: int):
    """Seek to a frame, falling back to sequential reads when seeking fails."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if ok:
        return frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame, j = None, 0
    while j <= idx:
        ok, current = cap.read()
        if not ok:
            break
        frame, j = current, j + 1
    return frame


def extract_video(video_path: Path, output_dir: Path, force: bool = False) -> bool:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [ERROR] cannot open {video_path}")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or fps <= 0:
        print(f"  [ERROR] no readable fps: {video_path}")
        cap.release()
        return False

    duration = total / fps
    print(f"  fps={fps:.2f}  frames={total}  duration={duration:.3f}s")
    if abs(duration - TARGET_SECONDS) > 0.5:
        print(f"  [WARN] duration deviates from {TARGET_SECONDS}s, check the concatenation")

    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for i in range(N_FRAMES):
        idx = min(int(round(i * fps)), total - 1)   # clamp short videos to the last frame
        out_path = output_dir / f"{i:03d}_AI.jpg"
        if out_path.exists() and not force:
            written += 1
            continue
        frame = read_frame_at(cap, idx)
        if frame is None:
            print(f"  [ERROR] cannot read frame {idx}")
            continue
        cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        written += 1

    cap.release()
    print(f"  [OK] {written}/{N_FRAMES} frames -> {output_dir}")
    return written == N_FRAMES


def process_folder(root: Path, pattern: str, force: bool):
    if not root.exists():
        sys.exit(f"input folder not found: {root}")

    videos = sorted(p for p in root.rglob(pattern)
                    if p.is_file() and p.name != "video_real.mp4")
    if not videos:
        sys.exit(f"no videos matching '{pattern}' under {root}\n"
                 f"generated files are named like video_Wan-2.2-I2V-A14B_stage-aware.mp4")

    print(f"matched {len(videos)} videos\n" + "=" * 70)
    done = 0
    for v in videos:
        print(f"\n{v.relative_to(root)}")
        if extract_video(v, v.parent / f"{v.stem}_frames", force):
            done += 1

    print("\n" + "=" * 70)
    print(f"completed {done}/{len(videos)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_folder", nargs="?", default=DEFAULT_DATA_ROOT,
                    help="dataset root, or set SURGVEO_DATA_ROOT")
    ap.add_argument("--pattern", default="video_Wan-*.mp4",
                    help="glob for the videos to process, generated videos by default")
    ap.add_argument("--force", action="store_true", help="overwrite existing frames")
    args = ap.parse_args()
    process_folder(Path(args.input_folder), args.pattern, args.force)


if __name__ == "__main__":
    main()
