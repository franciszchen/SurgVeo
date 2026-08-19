#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SurgVeo batch generation with Wan2.2-I2V-A14B.

Generates an 8-second surgical video continuation from a real first frame plus a
text prompt. Wan2.2 produces at most ~5 s per call (81 frames @ 16 fps), so each
sample is generated in two chained segments:

    clip1 = I2V(real first frame)      ~5 s
    clip2 = I2V(last frame of clip1)   remainder
    final = clip1 + clip2[1:], trimmed to exactly 8.000 s

Outputs, written next to video_real.mp4 in each sample folder:
    video_Wan-{WAN_VERSION}_{PROMPT_VERSION}.mp4
    video_Wan-{WAN_VERSION}_{PROMPT_VERSION}_frames/000_AI.jpg ... 008_AI.jpg

Scheduling: one independent worker per GPU. Single-GPU workers give higher total
throughput than multi-GPU ulysses parallelism, whose efficiency is below 100%.

Seeds are derived deterministically from the sample name, prompt version, salt and
run tag, so any run can be reproduced exactly.

Configuration:
    Set the three paths once, either as environment variables or as options.

    export WAN_ROOT=/path/to/Wan2.2                 # directory holding generate.py
    export WAN_CKPT_DIR=/path/to/Wan2.2-I2V-A14B    # MoE checkpoint directory
    export SURGVEO_DATA_ROOT=/path/to/surgveo/data  # holds PitVis/ and AutoLaparo/
    export SURGVEO_GPUS=0,1,2,3                     # one worker per GPU

Usage:
    python generate_wan22.py --dry-run                      # inspect job list first
    python generate_wan22.py --limit 1 --datasets PitVis    # smoke test
    nohup python generate_wan22.py > run.log 2>&1 &         # full run

    # or without environment variables
    python generate_wan22.py --wan-root /path/to/Wan2.2 \
        --ckpt-dir /path/to/Wan2.2-I2V-A14B \
        --data-root /path/to/surgveo/data --gpus 0,1,2,3
"""

import argparse
import csv
import hashlib
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2

# Paths are read from the environment so no local layout is hard-coded. Either
# export these variables or pass the matching command-line options.
DEFAULT_WAN_ROOT = os.environ.get("WAN_ROOT", "./Wan2.2")
DEFAULT_DATA_ROOT = os.environ.get("SURGVEO_DATA_ROOT", "./data")
DEFAULT_CKPT_DIR = os.environ.get("WAN_CKPT_DIR", "./Wan2.2-I2V-A14B")
DEFAULT_GPUS = os.environ.get("SURGVEO_GPUS", "0")
DEFAULT_WAN_VERSION = "2.2-I2V-A14B"

TARGET_SECONDS = 8.0
N_EVAL_FRAMES = 9          # one frame per second, t = 0..8

# ---------------------------------------------------------------------------
# Prompt templates. Wording differs slightly between the two tracks.
# ---------------------------------------------------------------------------
PITVIS_OPENING = (
    "Please generate an 8-second video depicting the next step in an endoscopic "
    "pituitary surgery procedure."
)
PITVIS_STAGE = "The current stage of the surgery is the {stage}."
PITVIS_BODY = (
    "The scene should present a realistic surgical environment viewed through the "
    "endoscopic camera, showing clear anatomical structures. The lighting should mimic "
    "the cool-light illumination typical of endoscopic surgery. Ensure that the generated "
    "video includes smooth camera adjustments to maintain focus on the surgical site, as "
    "well as subtle movements of surrounding tissues caused by instrument interaction. "
    "The texture, color, and responsiveness of the tissue should be anatomically accurate. "
    "The overall flow of the procedure must be logical and consistent with real-world "
    "surgical practices."
)

AUTOLAPARO_OPENING = (
    "Please generate an 8-second video depicting the next step in a laparoscopic "
    "hysterectomy procedure."
)
AUTOLAPARO_STAGE = "The current stage of the surgery is {stage}."
AUTOLAPARO_BODY = (
    "The scene should present a realistic surgical environment viewed through the "
    "laparoscopic camera, showing clear anatomical structures. The lighting should mimic "
    "the cool-light illumination typical of laparoscopic surgery. Ensure that the generated "
    "video includes smooth camera adjustments to maintain focus on the surgical site, as "
    "well as subtle movements of surrounding tissues caused by instrument interaction. "
    "The tissue texture, color, and responsiveness should be anatomically accurate. "
    "The overall flow of the procedure must be logical and consistent with real-world "
    "surgical practices."
)

PROMPT_SPEC = {
    "PitVis": (PITVIS_OPENING, PITVIS_STAGE, PITVIS_BODY),
    "AutoLaparo": (AUTOLAPARO_OPENING, AUTOLAPARO_STAGE, AUTOLAPARO_BODY),
}

# Official phase labels, used to validate names parsed from sample folders.
CANON_STAGES = {
    "PitVis": [
        "nasal corridor creation", "anterior sphenoidotomy", "septum displacement",
        "sphenoid sinus clearance", "haemostasis", "sellotomy", "durotomy",
        "tumour excision", "synthetic graft placement", "fat graft placement",
        "dural sealant", "debris clearance",
    ],
    "AutoLaparo": [
        "preparation", "dividing ligament and peritoneum",
        "dividing uterine vessels and ligament", "transecting the vagina",
        "specimen removal", "suturing", "washing",
    ],
}

SAMPLE_RE = re.compile(
    r"^(?P<ds>[A-Za-z]+)-(?P<vid>Vid\d+)-(?P<start>\d+)-(?P<end>\d+)-(?P<stage>.*)$"
)

STAGE_ALIASES = {"stage", "stage-aware", "stage_aware"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def norm_stage(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.replace("_", " ").replace("-", " ")).strip().lower()


def parse_sample_dir(name: str):
    m = SAMPLE_RE.match(name)
    if not m:
        return None
    return {
        "dataset_tag": m.group("ds"),
        "vid": m.group("vid"),
        "start": int(m.group("start")),
        "end": int(m.group("end")),
        "stage": norm_stage(m.group("stage")),
    }


def build_prompt(dataset: str, prompt_version: str, stage: str) -> str:
    opening, stage_tpl, body = PROMPT_SPEC[dataset]
    if prompt_version == "baseline":
        return f"{opening} {body}"
    if prompt_version in STAGE_ALIASES:
        return f"{opening} {stage_tpl.format(stage=stage)} {body}"
    raise ValueError(f"unknown prompt version: {prompt_version}")


def stable_seed(*parts) -> int:
    h = hashlib.md5("::".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


def read_all_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"video decoded to 0 frames: {path}")
    if not fps or fps <= 0 or fps > 240:
        fps = 16.0
    return frames, float(fps)


def write_video(frames, path: Path, fps: float):
    # libx264 first for player compatibility, fall back to OpenCV's mp4v.
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio
        writer = imageio.get_writer(
            str(path), fps=fps, codec="libx264", quality=8,
            macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"],
        )
        for f in frames:
            writer.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        writer.close()
        return
    except Exception:
        pass
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def next_4n_plus_1(n: int) -> int:
    # Wan requires frame_num % 4 == 1.
    n = max(5, int(n))
    while n % 4 != 1:
        n += 1
    return n


def gpu_free_mb(gpu: str):
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={gpu}",
             "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        if out.returncode != 0:
            return None
        free, total = out.stdout.strip().split(",")
        return int(free.strip()), int(total.strip())
    except Exception:
        return None


def wait_for_gpu(gpu: str, need_mb: int, timeout_s: int, log_path: Path) -> bool:
    if need_mb <= 0:
        return True
    deadline = time.time() + timeout_s
    warned = False
    while time.time() < deadline:
        r = gpu_free_mb(gpu)
        if r is None:
            return True
        free, total = r
        if free >= need_mb:
            return True
        if not warned:
            log_write(log_path, f"\n[WAIT] GPU{gpu} free {free}/{total} MiB, "
                                f"need {need_mb} MiB\n")
            warned = True
        time.sleep(30)
    return False


def log_write(log_path: Path, text: str):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(text)


def tail_error(log_path: Path) -> str:
    """Pull the informative lines out of a failed generate.py log."""
    try:
        lines = open(log_path, encoding="utf-8", errors="replace").readlines()
    except Exception:
        return ""
    body = [ln.rstrip() for ln in lines
            if ln.strip() and not ln.startswith(("$ ", "=", "["))]
    oom = [ln for ln in body if "out of memory" in ln or "capacity of" in ln]
    picked = (oom[-1:] + body[-3:]) if oom else body[-4:]
    return " / ".join(picked)[-400:]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def run_wan_once(args, gpu, image_path, prompt, frame_num, seed,
                 save_file: Path, log_path: Path, mem_saver: int = 0) -> None:
    """mem_saver: 0 = full speed, 1 = bf16 + weight offload, 2 = also T5 on CPU."""
    cmd = [
        sys.executable, "generate.py",
        "--task", "i2v-A14B",
        "--size", args.size,
        "--ckpt_dir", str(args.ckpt_dir),
        "--image", str(image_path),
        "--prompt", prompt,
        "--frame_num", str(frame_num),
        "--base_seed", str(seed),
        "--save_file", str(save_file),
        "--sample_steps", str(args.sample_steps),
    ]
    if mem_saver >= 1:
        cmd += ["--offload_model", "True", "--convert_model_dtype"]
    else:
        cmd += ["--offload_model", "False"]
        if args.convert_model_dtype:
            cmd.append("--convert_model_dtype")
    if mem_saver >= 2:
        cmd.append("--t5_cpu")
    if args.extra_args:
        cmd.extend(args.extra_args.split())

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    if not wait_for_gpu(gpu, args.min_free_gb * 1024, args.gpu_wait_timeout, log_path):
        raise RuntimeError(f"GPU{gpu} still short of free memory after "
                           f"{args.gpu_wait_timeout}s (need {args.min_free_gb} GB)")

    tag = ["full", "offload", "offload+t5cpu"][min(mem_saver, 2)]
    log_write(log_path, f"\n{'='*70}\n[{datetime.now():%H:%M:%S}] GPU{gpu} "
                        f"frame_num={frame_num} seed={seed} mode={tag}\n"
                        f"$ {' '.join(cmd)}\n{'='*70}\n")

    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(args.wan_root), env=env,
                              stdout=lf, stderr=subprocess.STDOUT, text=True)

    if proc.returncode != 0:
        detail = tail_error(log_path)
        if "out of memory" in detail.lower():
            raise MemoryError(detail)
        raise RuntimeError(f"generate.py exited {proc.returncode} | {detail} "
                           f"(full log: {log_path})")
    if not save_file.exists():
        raise RuntimeError(f"generate.py succeeded but produced no {save_file}")
    log_write(log_path, f"\n[OK] {(time.time()-t0)/60:.1f} min -> {save_file}\n")


# Remember the memory level each GPU actually tolerates, so later jobs skip the
# doomed full-speed attempt.
_LEARNED_LEVEL = {}
_LEVEL_LOCK = threading.Lock()


def run_wan_with_fallback(args, gpu, image_path, prompt, frame_num, seed,
                          save_file, log_path) -> None:
    with _LEVEL_LOCK:
        start = max(args.mem_saver, _LEARNED_LEVEL.get(gpu, args.mem_saver))
    levels = list(range(start, 3)) if args.auto_downgrade else [args.mem_saver]
    last = None
    for lvl in levels:
        try:
            run_wan_once(args, gpu, image_path, prompt, frame_num, seed,
                         save_file, log_path, mem_saver=lvl)
            with _LEVEL_LOCK:
                _LEARNED_LEVEL[gpu] = lvl
            return
        except MemoryError as exc:
            last = exc
            log_write(log_path, f"\n[OOM] level {lvl} failed, downgrading\n")
            save_file.unlink(missing_ok=True)
            time.sleep(10)
    raise RuntimeError(f"OOM even at the most conservative level | {last}")


def ensure_clip(args, gpu, image_path, prompt, frame_num, seed,
                save_file: Path, log_path: Path) -> None:
    """Reuse an existing clip with the right frame count, so a crashed run resumes."""
    if save_file.exists() and not args.force_clips:
        try:
            cap = cv2.VideoCapture(str(save_file))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if n == frame_num:
                log_write(log_path, f"\n[REUSE] {save_file.name} ({n} frames)\n")
                return
            log_write(log_path, f"\n[REDO] {save_file.name} has {n} != {frame_num}\n")
        except Exception:
            pass
        save_file.unlink(missing_ok=True)
    run_wan_with_fallback(args, gpu, image_path, prompt, frame_num, seed,
                          save_file, log_path)


def sync_outputs(arc_mp4: Path, arc_frames: Path, out_mp4: Path, out_frames: Path):
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(arc_mp4, out_mp4)
    if out_frames.exists():
        shutil.rmtree(out_frames)
    shutil.copytree(arc_frames, out_frames)


# ---------------------------------------------------------------------------
# One sample x one prompt version
# ---------------------------------------------------------------------------
def process_job(args, gpu: str, job: dict) -> dict:
    sample_dir = Path(job["sample_dir"])
    tag = f"Wan-{args.wan_version}_{job['prompt_version']}"
    if args.run_tag:
        tag += f"_{args.run_tag}"

    # Archive copy lives outside the dataset tree for packaging and backup.
    arc_dir = args.video_dir / job["dataset"] / sample_dir.name
    arc_mp4 = arc_dir / f"video_{tag}.mp4"
    arc_frames = arc_dir / f"video_{tag}_frames"
    # Dataset copy sits beside video_real.mp4 for side-by-side review.
    out_mp4 = sample_dir / f"video_{tag}.mp4"
    out_frames = sample_dir / f"video_{tag}_frames"
    log_suffix = f"__{args.run_tag}" if args.run_tag else ""
    log_path = args.log_dir / f"{sample_dir.name}__{job['prompt_version']}{log_suffix}.log"

    result = dict(job)
    result.update(gpu=gpu, out_mp4=str(arc_mp4), status="pending", error="")

    have_arc = arc_mp4.exists() and arc_frames.is_dir()
    have_ds = out_mp4.exists() and out_frames.is_dir()
    if have_arc and have_ds and not args.force:
        result["status"] = "skipped"
        return result
    if have_arc and not args.force:
        sync_outputs(arc_mp4, arc_frames, out_mp4, out_frames)
        result["status"] = "restored"
        return result

    first_frames = sorted((sample_dir / "video_real_frames").glob("000_*.jpg"))
    if not first_frames:
        result.update(status="failed", error="no first frame 000_*.jpg")
        return result

    work = args.scratch_dir / f"{sample_dir.name}__{job['prompt_version']}{log_suffix}"
    work.mkdir(parents=True, exist_ok=True)
    log_write(log_path, f"\n\n{'#'*70}\n# RUN {args.stamp}  {sample_dir.name} "
                        f"[{job['prompt_version']}]  GPU{gpu}\n{'#'*70}\n")

    try:
        seed = stable_seed(sample_dir.name, job["prompt_version"],
                           args.seed_salt, args.run_tag)
        prompt = job["prompt"]

        clip1 = work / "clip1.mp4"
        ensure_clip(args, gpu, first_frames[0], prompt,
                    args.clip1_frames, seed, clip1, log_path)
        f1, fps = read_all_frames(clip1)

        need_total = int(round(TARGET_SECONDS * fps)) + 1
        frames_all = list(f1)

        if len(f1) < need_total:
            # clip2's first frame reproduces the conditioning image, so generate one
            # extra frame and drop it when concatenating.
            missing = need_total - len(f1)
            c2n = next_4n_plus_1(args.clip2_frames if args.clip2_frames > 0
                                 else missing + 1)
            cond = work / "cond_frame.png"      # PNG avoids a second JPEG compression
            cv2.imwrite(str(cond), f1[-1])
            clip2 = work / "clip2.mp4"
            ensure_clip(args, gpu, cond, prompt, c2n, seed + 1, clip2, log_path)
            f2, _ = read_all_frames(clip2)
            frames_all.extend(f2[1:])

        if len(frames_all) < need_total:
            log_write(log_path, f"\n[WARN] only {len(frames_all)}/{need_total} frames, "
                                f"padding with the last frame\n")
            while len(frames_all) < need_total:
                frames_all.append(frames_all[-1])
        final = frames_all[:need_total]

        arc_dir.mkdir(parents=True, exist_ok=True)
        write_video(final, arc_mp4, fps)

        if arc_frames.exists():
            shutil.rmtree(arc_frames)
        arc_frames.mkdir(parents=True, exist_ok=True)
        real_names = sorted(p.name for p in (sample_dir / "video_real_frames").glob("*.jpg"))
        for i in range(N_EVAL_FRAMES):
            idx = min(int(round(i * fps)), len(final) - 1)
            if args.frame_naming == "ai":
                fname = f"{i:03d}_AI.jpg"
            elif args.frame_naming == "mirror" and len(real_names) >= N_EVAL_FRAMES:
                fname = real_names[i]
            else:
                fname = f"{i:03d}_00_{idx:05d}.jpg"
            cv2.imwrite(str(arc_frames / fname), final[idx],
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        if not args.no_dataset_copy:
            sync_outputs(arc_mp4, arc_frames, out_mp4, out_frames)

        result.update(status="ok", n_frames=len(final), fps=round(fps, 3), seed=seed)

    except Exception as exc:
        result.update(status="failed", error=str(exc))
        log_write(log_path, f"\n[FAIL] {exc}\n{traceback.format_exc()}\n")
    finally:
        if args.discard_clips:
            shutil.rmtree(work, ignore_errors=True)

    return result


# ---------------------------------------------------------------------------
# Job list
# ---------------------------------------------------------------------------
def build_jobs(args):
    jobs, warnings = [], []
    for dataset in args.datasets:
        ds_root = args.data_root / dataset
        if not ds_root.is_dir():
            warnings.append(f"missing dataset directory, skipped: {ds_root}")
            continue
        for sample_dir in sorted(p for p in ds_root.iterdir() if p.is_dir()):
            if not (sample_dir / "video_real_frames").is_dir():
                warnings.append(f"no video_real_frames, skipped: {sample_dir.name}")
                continue
            meta = parse_sample_dir(sample_dir.name)
            if meta is None:
                warnings.append(f"folder name does not match pattern: {sample_dir.name}")
                continue
            if meta["stage"] not in CANON_STAGES[dataset]:
                warnings.append(f"stage not in official list -> '{meta['stage']}' "
                                f"({sample_dir.name})")
            for pv in args.prompt_versions:
                jobs.append({
                    "dataset": dataset,
                    "sample": sample_dir.name,
                    "sample_dir": str(sample_dir),
                    "stage": meta["stage"],
                    "prompt_version": pv,
                    "prompt": build_prompt(dataset, pv, meta["stage"]),
                })
    if args.limit:
        # Truncate by sample, not by job, so both prompt versions stay paired.
        keep, seen = [], []
        for j in jobs:
            if j["sample"] not in seen:
                if len(seen) >= args.limit:
                    continue
                seen.append(j["sample"])
            keep.append(j)
        jobs = keep
    return jobs, warnings


def preflight(args, gpus):
    """Catch configuration errors that would otherwise fail every job in the run."""
    problems = []
    if not args.ckpt_dir.is_dir():
        problems.append(f"checkpoint directory not found: {args.ckpt_dir}")
    else:
        missing = [d for d in ("high_noise_model", "low_noise_model")
                   if not (args.ckpt_dir / d).is_dir()]
        if missing:
            problems.append(f"checkpoint directory missing {missing}: i2v-A14B is a "
                            f"MoE model and needs both expert weights")
    probe = subprocess.run(
        [sys.executable, "-c", "import torch, wan; print(torch.__version__)"],
        cwd=str(args.wan_root), capture_output=True, text=True)
    if probe.returncode != 0:
        last = probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else ""
        problems.append(f"cannot import torch/wan with {sys.executable}: {last}")
    if problems:
        print("Preflight failed:")
        for p in problems:
            print(f"  [x] {p}")
        sys.exit(1)

    print("GPU status:")
    for g in gpus:
        r = gpu_free_mb(g)
        if r is None:
            print(f"  GPU{g}: query failed (nvidia-smi unavailable)")
        else:
            free, total = r
            flag = "" if free > 70 * 1024 else "  <-- low, may need --mem-saver"
            print(f"  GPU{g}: {free/1024:.1f} / {total/1024:.1f} GB free{flag}")
    print("-" * 78)


def write_manifest(path: Path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["dataset"], x["sample"],
                                             x["prompt_version"])):
            w.writerow(r)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="SurgVeo batch generation with Wan2.2")
    ap.add_argument("--wan-root", default=DEFAULT_WAN_ROOT,
                    help="directory holding generate.py, or set WAN_ROOT")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                    help="dataset root, or set SURGVEO_DATA_ROOT")
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR,
                    help="Wan2.2-I2V-A14B checkpoints, or set WAN_CKPT_DIR")
    ap.add_argument("--gpus", default=DEFAULT_GPUS,
                    help="physical GPU ids, comma separated, or set SURGVEO_GPUS")
    ap.add_argument("--wan-version", default=DEFAULT_WAN_VERSION,
                    help="version tag written into output filenames")
    ap.add_argument("--datasets", default="PitVis,AutoLaparo")
    ap.add_argument("--prompt-versions", default="baseline,stage-aware")

    ap.add_argument("--size", default="1280*720")
    ap.add_argument("--sample-steps", type=int, default=40)
    ap.add_argument("--clip1-frames", type=int, default=81, help="must be 4n+1")
    ap.add_argument("--clip2-frames", type=int, default=0,
                    help="0 = size to the remaining gap (faster), 81 = native length (safer)")
    ap.add_argument("--convert-model-dtype", action="store_true")
    ap.add_argument("--mem-saver", type=int, default=0, choices=[0, 1, 2],
                    help="0 = full speed (~80 GB), 1 = offload + bf16, 2 = also T5 on CPU")
    ap.add_argument("--no-auto-downgrade", dest="auto_downgrade", action="store_false",
                    help="do not retry at a lower memory level after an OOM")
    ap.add_argument("--min-free-gb", type=int, default=0,
                    help="wait until the GPU has this much free memory, 0 = no check")
    ap.add_argument("--gpu-wait-timeout", type=int, default=3600)
    ap.add_argument("--extra-args", default="", help="passed through to generate.py")

    ap.add_argument("--seed-salt", default="surgveo-v1",
                    help="change to draw a different set of results")
    ap.add_argument("--run-tag", default="",
                    help="repeat-run label such as run1, appended to filenames and seeds")
    ap.add_argument("--frame-naming", default="ai", choices=["ai", "indexed", "mirror"],
                    help="ai = 000_AI.jpg, indexed = 000_00_00016.jpg, "
                         "mirror = reuse video_real_frames names")
    ap.add_argument("--force", action="store_true", help="overwrite existing results")
    ap.add_argument("--force-clips", action="store_true",
                    help="regenerate intermediate clips instead of reusing valid ones")
    ap.add_argument("--discard-clips", action="store_true",
                    help="delete clip1/clip2 afterwards, they are kept by default for resume")
    ap.add_argument("--no-dataset-copy", action="store_true",
                    help="write only to the archive directory")
    ap.add_argument("--limit", type=int, default=0, help="process the first N samples only")
    ap.add_argument("--abort-after", type=int, default=5,
                    help="stop after N consecutive failures, 0 = never")
    ap.add_argument("--dry-run", action="store_true", help="print the job list and exit")
    ap.add_argument("--out-dir", default="", help="logs and manifests")
    args = ap.parse_args()

    args.wan_root = Path(args.wan_root).resolve()
    args.data_root = Path(args.data_root).resolve()
    args.ckpt_dir = Path(args.ckpt_dir).resolve()
    args.datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    args.prompt_versions = [p.strip() for p in args.prompt_versions.split(",") if p.strip()]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Fixed, un-timestamped output root so repeat runs accumulate. Must be absolute
    # because the generate.py subprocess runs with cwd = wan_root.
    out_dir = (Path(args.out_dir) if args.out_dir
               else args.data_root.parent / "wan_output").resolve()
    args.out_root, args.stamp = out_dir, stamp
    args.log_dir = out_dir / "logs"
    args.scratch_dir = out_dir / "clips"
    args.video_dir = out_dir / "videos"
    for d in (args.log_dir, args.scratch_dir, args.video_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.clip1_frames % 4 != 1:
        sys.exit(f"--clip1-frames must be 4n+1, got {args.clip1_frames}")
    if not (args.wan_root / "generate.py").exists():
        sys.exit(f"not found: {args.wan_root / 'generate.py'}")

    if not args.dry_run:
        preflight(args, gpus)

    jobs, warnings = build_jobs(args)

    print("=" * 78)
    print(f"data root   : {args.data_root}")
    print(f"output dir  : {out_dir}")
    print(f"datasets    : {args.datasets}   prompts: {args.prompt_versions}")
    print(f"gpus        : {gpus}   jobs: {len(jobs)}")
    print("=" * 78)
    for w in warnings:
        print(f"  [!] {w}")
    if warnings:
        print("-" * 78)

    if args.dry_run:
        counts = {}
        for j in jobs:
            counts[(j["dataset"], j["stage"])] = counts.get((j["dataset"], j["stage"]), 0) + 1
        print("\nParsed stages:")
        for (ds, st), n in sorted(counts.items()):
            flag = "OK" if st in CANON_STAGES.get(ds, []) else "??"
            print(f"  [{flag}] {ds:12s} {st:45s} x{n}")
        example = next((j for j in jobs if j["prompt_version"] in STAGE_ALIASES), None)
        if example:
            print(f"\nExample stage-aware prompt\n  sample: {example['sample']}"
                  f"\n  {example['prompt']}")
        print(f"\nWill produce: video_Wan-{args.wan_version}_{{baseline,stage-aware}}.mp4 "
              f"plus matching _frames/ directories")
        return

    if not jobs:
        sys.exit("nothing to do, check --data-root and folder naming")

    q = queue.Queue()
    for j in jobs:
        q.put(j)
    results, lock = [], threading.Lock()
    counter = {"done": 0, "streak": 0}
    abort = threading.Event()
    t_start = time.time()

    def worker(gpu):
        while not abort.is_set():
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            try:
                try:
                    r = process_job(args, gpu, job)
                except Exception as exc:
                    r = dict(job, gpu=gpu, status="failed", error=f"worker error: {exc}")
                with lock:
                    results.append(r)
                    counter["done"] += 1
                    counter["streak"] = counter["streak"] + 1 if r["status"] == "failed" else 0
                    done, total = counter["done"], len(jobs)
                    elapsed = time.time() - t_start
                    eta = elapsed / done * (total - done) if done else 0
                    icon = {"ok": "OK", "skipped": "--", "restored": "CP",
                            "failed": "!!"}.get(r["status"], "??")
                    print(f"[{done}/{total}] [{icon}] GPU{gpu} {r['sample']} "
                          f"({r['prompt_version']}) | {elapsed/3600:.1f}h elapsed, "
                          f"ETA {eta/3600:.1f}h"
                          + (f" | {r['error']}" if r["status"] == "failed" else ""),
                          flush=True)
                    if 0 < args.abort_after <= counter["streak"]:
                        abort.set()
                        print(f"\n{'!'*78}\nAborted after {counter['streak']} consecutive "
                              f"failures, most likely a configuration problem."
                              f"\nLogs: {args.log_dir}"
                              f"\nRe-run the '$ ' command from a log by hand to see the "
                              f"real error.\n{'!'*78}\n", flush=True)
            finally:
                q.task_done()

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    cols = ["dataset", "sample", "stage", "prompt_version", "run_tag", "status", "gpu",
            "n_frames", "fps", "seed", "run", "out_mp4", "error", "prompt"]
    for r in results:
        r["run"] = stamp

    snapshot = out_dir / "runs" / f"manifest_{stamp}.csv"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(snapshot, results, cols)

    # Cumulative manifest keeps the latest row per (sample, prompt_version).
    manifest = out_dir / "manifest.csv"
    merged = {}
    if manifest.exists():
        try:
            with open(manifest, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    merged[(row.get("sample"), row.get("prompt_version"))] = row
        except Exception:
            pass
    for r in results:
        merged[(r["sample"], r["prompt_version"])] = r
    write_manifest(manifest, list(merged.values()), cols)

    tally = {k: sum(1 for r in results if r["status"] == k)
             for k in ("ok", "skipped", "restored", "failed")}
    print("\n" + "=" * 78)
    print(f"ok {tally['ok']} | skipped {tally['skipped']} | restored {tally['restored']} "
          f"| failed {tally['failed']} | {(time.time()-t_start)/3600:.2f} h total")
    print(f"output root : {out_dir}")
    print(f"  manifest  : {manifest}")
    print(f"  snapshot  : {snapshot}")
    print(f"  logs      : {args.log_dir}")
    print(f"  clips     : {args.scratch_dir}")
    print(f"  videos    : {args.video_dir}")
    if tally["failed"]:
        print("\nFailures:")
        for r in results:
            if r["status"] == "failed":
                print(f"  {r['sample']} ({r['prompt_version']}): {r['error']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
