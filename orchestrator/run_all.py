"""
End-to-end runner for the dual-trajectory Jason-1 demo.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root, stage_paths


def _cmd_text(cmd):
    return " ".join(str(c) for c in cmd)


def _valid_file(path):
    path = Path(path)
    return path.exists() and path.is_file() and path.stat().st_size > 0


def _valid_all(paths):
    return all(_valid_file(p) for p in paths)


def _blender_cmd(script):
    blender = os.environ.get("BLENDER", "blender")
    return [blender, "--background", "--python", script, "--"]


def _version(cmd):
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        res = subprocess.run([exe] + cmd[1:], capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    text = (res.stdout or res.stderr).splitlines()
    return text[0] if text else None


def _git_hash():
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return res.stdout.strip() if res.returncode == 0 else None
    except Exception:
        return None


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _load_json_npz_field(npz_path, key):
    if not Path(npz_path).exists():
        return None
    try:
        data = np.load(npz_path, allow_pickle=False)
        if key not in data:
            return None
        return json.loads(str(data[key]))
    except Exception:
        return None


def _overview_summary(paths):
    p = paths["overview_npz"]
    if not p.exists():
        return {}
    try:
        data = np.load(p)
        return {
            "closest_approach_time_s": float(data["closest_approach_time_s"]),
            "closest_approach_distance_km": float(data["closest_approach_distance_km"]),
            "samples": int(len(data["t"])),
        }
    except Exception:
        return {}


def _relative_summary(paths):
    p = paths["relative_npz"]
    if not p.exists():
        return {}
    try:
        data = np.load(p)
        ranges = data["ranges"]
        return {
            "starting_range_m": float(ranges[0]),
            "ending_range_m": float(ranges[-1]),
            "samples": int(len(ranges)),
        }
    except Exception:
        return {}


def _write_manifest(args, run_root, paths, records, errors=None):
    ensure_run_tree(run_root)
    frame_dir = paths["relative_frames"]
    overview_frames = paths["overview_frames"]
    manifest = {
        "run_id": args.run_id,
        "output_path": str(Path(run_root).resolve()),
        "creation_timestamp_utc": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "git_commit": _git_hash(),
        "preview": bool(args.preview),
        "commands": [r for r in records if r.get("command")],
        "stages": records,
        "config_files": [
            "config/overview.yaml",
            "config/orbit.yaml",
            "config/scene.yaml",
            "config/satellite.yaml",
            "config/cameras.yaml",
        ],
        "orbital_parameters": _load_json_npz_field(paths["overview_npz"], "orbital_parameters_json"),
        "scene_resolution": "preview" if args.preview else "configured",
        "fps": args.fps,
        "frame_counts": {
            "overview_png": len(glob.glob(str(overview_frames / "frame_*.png"))),
            "relative_rgb": len(glob.glob(str(frame_dir / "frame_*_rgb.png"))),
            "relative_thermal": len(glob.glob(str(frame_dir / "frame_*_thermal.png"))),
            "relative_seg": len(glob.glob(str(frame_dir / "frame_*_seg.png"))),
            "relative_fused": len(glob.glob(str(frame_dir / "frame_*_fused.png"))),
        },
        "generated_files": {
            k: str(v) for k, v in paths.items() if Path(v).exists()
        },
        "overview": _overview_summary(paths),
        "relative": _relative_summary(paths),
        "perception_stages_completed": {
            "fusion": _valid_file(frame_dir / "frame_0000_fused.png"),
            "pnp": _valid_file(paths["relative_perception"] / "pnp_results.json"),
            "long_range_acquisition": _valid_file(paths["acquisition_video"]),
            "camera_pov": _valid_file(paths["camera_pov_video"]),
            "perception_outputs": _valid_file(paths["perception_outputs_video"]),
        },
        "errors": errors or [],
        "software_versions": {
            "python": platform.python_version(),
            "blender": _version([os.environ.get("BLENDER", "blender"), "--version"]),
            "ffmpeg": _version(["ffmpeg", "-version"]),
        },
    }
    with open(paths["manifest"], "w") as f:
        json.dump(_jsonable(manifest), f, indent=2)
    print(f"[done] manifest: {paths['manifest']}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--skip-overview", action="store_true")
    ap.add_argument("--skip-relative-trajectory", action="store_true")
    ap.add_argument("--skip-relative-render", action="store_true")
    ap.add_argument("--skip-render", action="store_true", help="Alias for --skip-relative-render")
    ap.add_argument("--skip-fusion", action="store_true")
    ap.add_argument("--skip-perception", action="store_true")
    ap.add_argument("--skip-camera-video", action="store_true")
    ap.add_argument("--skip-final-story", action="store_true")
    ap.add_argument("--final-story", action="store_true", help="Accepted for compatibility; final story runs unless skipped")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seg-epochs", type=int, default=20)
    ap.add_argument("--kp-epochs", type=int, default=30)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.skip_render:
        args.skip_relative_render = True

    os.chdir(REPO)
    run_root = resolve_run_root(args.run_id, args.output_root)
    ensure_run_tree(run_root)
    paths = stage_paths(run_root)
    records = []
    errors = []

    print(f"[run] run_id: {args.run_id}")
    print(f"[run] output root: {run_root}")
    print(f"[run] mode: {'preview' if args.preview else 'full'}")

    def run_stage(name, cmd, expected=None, skip=False, skip_reason=None):
        expected = expected or []
        if isinstance(expected, (str, Path)):
            expected = [expected]
        rec = {"stage": name, "expected": [str(p) for p in expected]}
        if skip:
            rec.update({"status": "skipped", "reason": skip_reason or "skip flag"})
            records.append(rec)
            print(f"[skip] {name}: {rec['reason']}")
            return
        if expected and _valid_all(expected) and not args.force:
            rec.update({"status": "skipped", "reason": "expected output exists"})
            records.append(rec)
            print(f"[skip] {name}: expected output exists")
            return
        rec["command"] = _cmd_text(cmd)
        records.append(rec)
        print(f"[run] {name}")
        print(f"$ {_cmd_text(cmd)}")
        t0 = time.time()
        try:
            result = subprocess.run(cmd, cwd=REPO)
            rc = result.returncode
        except FileNotFoundError as exc:
            rc = 127
            errors.append({"stage": name, "error": str(exc)})
        rec["elapsed_s"] = round(time.time() - t0, 2)
        rec["returncode"] = rc
        if rc == 0 and expected and not _valid_all(expected):
            rc = 1
            rec["returncode"] = rc
            rec["missing_outputs"] = [str(p) for p in expected if not _valid_file(p)]
            errors.append({"stage": name, "missing_outputs": rec["missing_outputs"]})
        if rc != 0:
            rec["status"] = "failed"
            errors.append({"stage": name, "returncode": rc})
            print(f"[failed] {name} exit={rc}")
            _write_manifest(args, run_root, paths, records, errors)
            sys.exit(rc)
        rec["status"] = "done"
        print(f"[done] {name}")

    overview_video = paths["overview_preview_video"] if args.preview else paths["overview_video"]
    overview_frames = int(args.frames or (16 if args.preview else 180))
    relative_frames = int(args.frames or (14 if args.preview else 0))
    camera_max_frames = int(args.frames or (40 if args.preview else 0))

    run_stage(
        "overview trajectory",
        [sys.executable, "dynamics/global_orbits.py", "--run-id", args.run_id, "--output-root", str(run_root)],
        expected=paths["overview_npz"],
        skip=args.skip_overview,
        skip_reason="--skip-overview",
    )

    overview_cmd = _blender_cmd("engine/render_overview.py") + [
        "--run-id", args.run_id,
        "--output-root", str(run_root),
        "--frames", str(overview_frames),
        "--fps", str(args.fps),
    ]
    if args.preview:
        overview_cmd.append("--preview")
    if args.force:
        overview_cmd.append("--force")
    run_stage(
        "overview render and encode",
        overview_cmd,
        expected=overview_video,
        skip=args.skip_overview,
        skip_reason="--skip-overview",
    )

    # Scene 2a: long-range acquisition (Jason at ~100 km through a narrow-FOV
    # sensor). Runs off the same Jason asset; independent of the relative
    # trajectory, so it slots in right after the overview.
    acq_cmd = _blender_cmd("engine/render_acquisition.py") + [
        "--run-id", args.run_id,
        "--output-root", str(run_root),
        "--frames", str(24 if args.preview else 144),
        "--fps", str(args.fps),
    ]
    if args.preview:
        acq_cmd.append("--preview")
    if args.force:
        acq_cmd.append("--force")
    run_stage(
        "long-range acquisition render",
        acq_cmd,
        expected=(run_root / "acquisition" / ("long_range_preview.mp4" if args.preview else "long_range.mp4")),
        skip=args.skip_overview,
        skip_reason="--skip-overview",
    )

    lr_cmd = [sys.executable, "demo/make_long_range.py", "--run-id", args.run_id,
              "--output-root", str(run_root), "--fps", str(args.fps)]
    if args.preview:
        lr_cmd.append("--preview")
    run_stage(
        "long-range acquisition video",
        lr_cmd,
        expected=paths["acquisition_video"],
        skip=args.skip_camera_video,
        skip_reason="--skip-camera-video",
    )

    run_stage(
        "relative trajectory",
        [sys.executable, "dynamics/trajectory.py", "--run-id", args.run_id, "--output-root", str(run_root), "--no-plot"],
        expected=paths["relative_npz"],
        skip=args.skip_relative_trajectory,
        skip_reason="--skip-relative-trajectory",
    )

    rel_cmd = _blender_cmd("engine/render_sequence.py") + [
        "--run-id", args.run_id,
        "--output-root", str(run_root),
    ]
    if relative_frames:
        rel_cmd += ["--frames", str(relative_frames)]
    if args.force:
        rel_cmd.append("--force")
    run_stage(
        "relative sensor render",
        rel_cmd,
        expected=[paths["relative_labels"], paths["relative_frames"] / "frame_0000_rgb.png"],
        skip=args.skip_relative_render,
        skip_reason="--skip-relative-render",
    )

    run_stage(
        "fusion",
        [sys.executable, "fusion/fuse_sequence.py", "--run-id", args.run_id, "--output-root", str(run_root)]
        + (["--force"] if args.force else []),
        expected=paths["relative_frames"] / "frame_0000_fused.png",
        skip=args.skip_fusion,
        skip_reason="--skip-fusion",
    )

    seg_ckpt = paths["relative_perception"] / "seg_unet.pt"
    kp_ckpt = paths["relative_perception"] / "kp_net.pt"
    if args.preview:
        records.append({"stage": "segmentation training", "status": "skipped", "reason": "preview mode"})
        records.append({"stage": "keypoint training", "status": "skipped", "reason": "preview mode"})
        print("[skip] segmentation training: preview mode")
        print("[skip] keypoint training: preview mode")
    else:
        run_stage(
            "segmentation training",
            [sys.executable, "perception/segmentation.py", "--train", "--epochs", str(args.seg_epochs),
             "--run-id", args.run_id, "--output-root", str(run_root)],
            expected=seg_ckpt,
            skip=args.skip_perception,
            skip_reason="--skip-perception",
        )
        run_stage(
            "keypoint training",
            [sys.executable, "perception/keypoints.py", "--train", "--epochs", str(args.kp_epochs),
             "--run-id", args.run_id, "--output-root", str(run_root)],
            expected=kp_ckpt,
            skip=args.skip_perception,
            skip_reason="--skip-perception",
        )

    run_stage(
        "PnP evaluation",
        [sys.executable, "perception/pnp.py", "--source", "gt", "--run-id", args.run_id, "--output-root", str(run_root)],
        expected=paths["relative_perception"] / "pnp_results.json",
        skip=args.skip_perception,
        skip_reason="--skip-perception",
    )

    cam_cmd = [sys.executable, "demo/make_camera_pov.py", "--run-id", args.run_id,
               "--output-root", str(run_root), "--fps", str(args.fps)]
    if args.preview:
        cam_cmd.append("--preview")
    if camera_max_frames:
        cam_cmd += ["--max-frames", str(camera_max_frames)]
    run_stage(
        "camera POV video",
        cam_cmd,
        expected=paths["camera_pov_video"],
        skip=args.skip_camera_video,
        skip_reason="--skip-camera-video",
    )

    per_cmd = [sys.executable, "demo/make_perception_outputs.py", "--run-id", args.run_id,
               "--output-root", str(run_root), "--fps", str(args.fps)]
    if args.preview:
        per_cmd.append("--preview")
    if camera_max_frames:
        per_cmd += ["--max-frames", str(camera_max_frames)]
    run_stage(
        "perception outputs video",
        per_cmd,
        expected=paths["perception_outputs_video"],
        skip=False,
    )

    final_out = paths["final_story_preview_video"] if args.preview else paths["final_story_video"]
    final_cmd = [sys.executable, "demo/make_final_story.py", "--run-id", args.run_id,
                 "--output-root", str(run_root), "--fps", str(args.fps), "--force"]
    if args.preview:
        final_cmd.append("--preview")
    run_stage(
        "final story and thumbnail",
        final_cmd,
        expected=[final_out, paths["thumbnail"]],
        skip=args.skip_final_story,
        skip_reason="--skip-final-story",
    )

    _write_manifest(args, run_root, paths, records, errors)

    print("=" * 60)
    print("All selected stages complete.")
    print(f"Run directory: {run_root}")
    print(f"Manifest: {paths['manifest']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
