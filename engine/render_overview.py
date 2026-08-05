"""
Render the Earth-centred orbital overview scene in Blender.

Run from the repo root:
    blender --background --python engine/render_overview.py -- --preview
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

try:
    import bpy
except ImportError as exc:  # pragma: no cover - exercised outside Blender.
    raise SystemExit("Blender Python is required for engine/render_overview.py") from exc

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Blender disables user site-packages; add them back so pip-installed deps work.
import importlib
import site as _site

_user_site = _site.USER_SITE
if _user_site and _user_site not in sys.path:
    sys.path.append(_user_site)

for pkg in ("yaml:pyyaml", "PIL:pillow"):
    mod, pip_name = pkg.split(":")
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", pip_name, "-q"], check=False)
        importlib.invalidate_caches()

from dynamics.global_orbits import DEFAULT_CONFIG, load_config, write_overview_scenario
from engine.overview_scene import build_scene, update_frame
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root


def _font(size, bold=False):
    from PIL import ImageFont

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _annotate_overview_frame(path, scenario, traj_idx):
    from PIL import Image, ImageDraw

    img = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    sep = float(scenario["separation_km"][traj_idx])
    t = float(scenario["t"][traj_idx])
    closest_sep = float(scenario["closest_approach_distance_km"])
    is_event = sep <= closest_sep + max(20.0, closest_sep * 0.50)
    title = "IMAGING OPPORTUNITY" if is_event else "ORBITAL CONJUNCTION OVERVIEW"
    sub = f"T+{t:.0f}s   separation {sep:.1f} km   closest T+{scenario['closest_approach_time_s']:.0f}s"
    box_h = max(58, h // 7)
    draw.rectangle((0, 0, w, box_h), fill=(0, 0, 0, 115))
    draw.text((w // 2, 16), title, fill=(255, 226, 86, 255), font=_font(max(18, w // 34), True), anchor="ma")
    draw.text((w // 2, 42), sub, fill=(224, 238, 255, 255), font=_font(max(12, w // 62)), anchor="ma")
    img.save(path)


def _parse_resolution(text):
    if text is None:
        return None
    if "x" in text:
        w, h = text.lower().split("x", 1)
    elif "," in text:
        w, h = text.split(",", 1)
    else:
        raise argparse.ArgumentTypeError("resolution must be WIDTHxHEIGHT or WIDTH,HEIGHT")
    return [int(w), int(h)]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--resolution", type=_parse_resolution, default=None)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-video", action="store_true")
    return ap.parse_args(argv)


def _encode_video(frames_dir, video_path, fps, force=False):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is unavailable; cannot encode overview video")
    if video_path.exists() and not force:
        print(f"[skip] overview video exists: {video_path}")
        return
    cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        str(int(fps)),
        "-i",
        str(frames_dir / "frame_%04d.png"),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video_path),
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed while encoding {video_path}")


def _clear_rendered_frames(frames_dir):
    for path in frames_dir.glob("frame_*.png"):
        path.unlink()


def _sample_indices_for_render(scenario, cfg, n_frames, preview=False):
    render_cfg = cfg["preview"] if preview else cfg["render"]
    fraction = float(render_cfg.get("time_window_fraction", cfg["render"].get("time_window_fraction", 1.0)))
    fraction = min(1.0, max(0.0, fraction))
    n = len(scenario["t"])
    if n_frames <= 1 or fraction <= 0.0:
        return np.array([int(scenario["closest_approach_frame"])], dtype=int)
    center = int(scenario["closest_approach_frame"])
    half_span = max(1, int(round((n - 1) * fraction * 0.5)))
    start = max(0, center - half_span)
    end = min(n - 1, center + half_span)
    sample_indices = np.linspace(start, end, n_frames)
    sample_indices = np.round(sample_indices).astype(int)
    sample_indices[n_frames // 2] = center
    return sample_indices


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    run_root = resolve_run_root(args.run_id, args.output_root)
    dirs = ensure_run_tree(run_root)
    overview_root = run_root / "overview"

    render_cfg = cfg["preview"] if args.preview else cfg["render"]
    n_frames = int(args.frames or render_cfg.get("frames", cfg["render"]["frames"]))
    fps = int(args.fps or render_cfg.get("fps", cfg["render"].get("fps", 24)))
    resolution = args.resolution or render_cfg.get("resolution", cfg["render"]["resolution"])

    frames_dir = overview_root / ("frames_preview" if args.preview else "frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    video_path = overview_root / (
        "orbital_overview_preview.mp4" if args.preview else "orbital_overview.mp4"
    )

    print(f"[overview] run_id: {args.run_id}")
    print(f"[overview] run directory: {run_root}")
    print(f"[overview] frame directory: {frames_dir}")
    print(f"[overview] video path: {video_path}")
    print(
        "[overview] Blender scale: 1 BU = %.1f km"
        % float(cfg["scale"]["km_per_blender_unit"])
    )

    npz_path, scenario = write_overview_scenario(cfg, run_root)
    print(f"[overview] trajectory samples: {len(scenario['t'])}")
    print(
        "[overview] closest approach: frame %d, t=%.1fs, %.3f km"
        % (
            scenario["closest_approach_frame"],
            scenario["closest_approach_time_s"],
            scenario["closest_approach_distance_km"],
        )
    )
    print(f"[overview] trajectory saved: {npz_path}")

    if video_path.exists() and not args.force:
        print(f"[skip] overview render exists: {video_path}")
        return 0
    if args.force:
        _clear_rendered_frames(frames_dir)

    scene_objects = build_scene(cfg, scenario, resolution=resolution, preview=args.preview)
    sample_indices = _sample_indices_for_render(scenario, cfg, n_frames, preview=args.preview)
    print(
        "[overview] render time window: T+%.1fs -> T+%.1fs"
        % (float(scenario["t"][sample_indices[0]]), float(scenario["t"][sample_indices[-1]]))
    )

    for out_idx, traj_idx in enumerate(sample_indices):
        out_path = frames_dir / f"frame_{out_idx:04d}.png"
        if out_path.exists() and not args.force:
            print(f"[skip] overview frame {out_idx:04d}: {out_path}")
            continue
        print(
            "[overview] render frame %04d/%04d using trajectory sample %d"
            % (out_idx, n_frames - 1, int(traj_idx))
        )
        update_frame(scene_objects, cfg, scenario, out_idx, n_frames, int(traj_idx))
        bpy.context.scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        _annotate_overview_frame(out_path, scenario, int(traj_idx))

    if not args.skip_video:
        _encode_video(frames_dir, video_path, fps=fps, force=True)
        print(f"[done] overview video: {video_path}")
    else:
        print("[skip] overview video (--skip-video)")
    return 0


if __name__ == "__main__":
    if "--" in sys.argv:
        script_args = sys.argv[sys.argv.index("--") + 1 :]
    else:
        script_args = []
    raise SystemExit(main(script_args))
