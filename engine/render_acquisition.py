"""
Scene 2a -- long-range acquisition.

Renders the *same* Jason-1 asset used by the close-up inspection, but viewed
through a narrow "telescope" FOV from ~100 km, so the target appears as a small,
dim, only-just-resolved object against black space. This is the honest depiction
of imaging at the conjunction range (~100 km) before the inspector closes in for
the detailed inspection in Scene 2b.

Run from the repo root:
    blender --background --python engine/render_acquisition.py -- --run-id <id>
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

try:
    import bpy
except ImportError as exc:  # pragma: no cover - only runs inside Blender.
    raise SystemExit("Blender Python is required for engine/render_acquisition.py") from exc

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Blender disables user site-packages; add them back so pip-installed deps work.
import importlib
import site as _site

_user_site = _site.USER_SITE
if _user_site and _user_site not in sys.path:
    sys.path.append(_user_site)

for pkg in ("yaml:pyyaml",):
    mod, pip_name = pkg.split(":")
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", pip_name, "-q"], check=False)
        importlib.invalidate_caches()

import yaml
from mathutils import Vector

from engine.scene import import_and_scale_target, reset_scene, setup_lights
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root

GLB = REPO / "assets" / "models" / "jason1" / "jason1.glb"
CFG_SAT = REPO / "config" / "satellite.yaml"

# The metre-scale import puts 1 Blender unit = 1 m (the 15.9 m solar-panel span
# measures 15.9 BU after import_and_scale_target), so 1 km = 1000 Blender units.
BU_PER_KM = 1000.0


def _load_sat_cfg():
    with open(CFG_SAT) as f:
        return yaml.safe_load(f)


def _setup_camera(focal_mm, sensor_mm):
    bpy.ops.object.camera_add(location=(0, -1000, 0))
    cam = bpy.context.active_object
    cam.name = "AcquisitionCam"
    bpy.context.scene.camera = cam
    cam.data.lens = float(focal_mm)
    cam.data.sensor_width = float(sensor_mm)
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.clip_start = 1.0
    cam.data.clip_end = 1000000.0
    return cam


def _black_world():
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs["Strength"].default_value = 0.0


def _look_at(obj, target):
    direction = Vector(target) - obj.location
    if direction.length < 1e-9:
        return
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _encode_video(frames_dir, video_path, fps):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("[acq] ffmpeg unavailable; frames written but no video")
        return
    cmd = [
        ffmpeg, "-y", "-framerate", str(int(fps)),
        "-i", str(frames_dir / "acq_%04d.png"),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video_path),
    ]
    if subprocess.run(cmd).returncode != 0:
        raise RuntimeError(f"ffmpeg failed encoding {video_path}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--frames", type=int, default=144)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--resolution", default=None)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--force", action="store_true")
    # Range (km) sweeps from start to end across the clip -- the inspector is
    # still ~100 km out and slowly closing; the target grows only slightly.
    ap.add_argument("--range-start-km", type=float, default=120.0)
    ap.add_argument("--range-end-km", type=float, default=100.0)
    ap.add_argument("--focal-mm", type=float, default=6000.0)
    ap.add_argument("--sensor-mm", type=float, default=36.0)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_root = resolve_run_root(args.run_id, args.output_root)
    ensure_run_tree(run_root)
    acq_root = run_root / "acquisition"
    frames_dir = acq_root / ("frames_preview" if args.preview else "frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    video_path = acq_root / (
        "long_range_preview.mp4" if args.preview else "long_range.mp4"
    )

    n_frames = 24 if args.preview else int(args.frames)
    fps = int(args.fps)
    if args.resolution:
        w, h = args.resolution.lower().replace(",", "x").split("x")
        resolution = (int(w), int(h))
    else:
        resolution = (854, 480) if args.preview else (1280, 720)

    if video_path.exists() and not args.force:
        print(f"[skip] acquisition render exists: {video_path}")
        return 0

    sat_cfg = _load_sat_cfg()
    scale_factor = float(sat_cfg["target_scale_factor"])
    model_unit_scale = float(sat_cfg.get("model_unit_scale", 1.0))

    reset_scene()
    _black_world()
    objs, target_root, _orig, _slots = import_and_scale_target(
        str(GLB), scale_factor, model_unit_scale=model_unit_scale
    )
    target_root.location = Vector((0.0, 0.0, 0.0))
    setup_lights()
    # Add a brighter key sun angled to light the camera-facing side of the target
    # (camera sits on -Y). Without it the acquisition speck is mostly in shadow
    # and the optical-zoom inset in the overlay shows nothing.
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 0))
    key = bpy.context.active_object
    key.name = "AcquisitionKeySun"
    key.data.energy = 6.0
    key.data.angle = math.radians(0.53)
    key.rotation_euler = Vector((0.35, 1.0, -0.45)).to_track_quat("-Z", "Y").to_euler()

    scene = bpy.context.scene
    scene.render.resolution_x = int(resolution[0])
    scene.render.resolution_y = int(resolution[1])
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.engine = "BLENDER_EEVEE"
    try:
        scene.eevee.taa_render_samples = 8 if args.preview else 24
    except AttributeError:
        pass

    cam = _setup_camera(args.focal_mm, args.sensor_mm)

    print(f"[acq] run_id: {args.run_id}")
    print(f"[acq] frames: {n_frames}  resolution: {resolution}")
    print(f"[acq] range sweep: {args.range_start_km:.0f} -> {args.range_end_km:.0f} km")

    for i in range(n_frames):
        u = 0.0 if n_frames <= 1 else i / float(n_frames - 1)
        range_km = args.range_start_km + (args.range_end_km - args.range_start_km) * u
        dist_bu = range_km * BU_PER_KM
        cam.location = Vector((0.0, -dist_bu, 0.0))
        _look_at(cam, (0.0, 0.0, 0.0))

        # Slow, tumble of the target so it reads as a free-flying object.
        target_root.rotation_euler = (
            math.radians(12.0 * u),
            math.radians(38.0 * u + 8.0),
            math.radians(20.0 * u),
        )
        bpy.context.view_layer.update()

        out_path = frames_dir / f"acq_{i:04d}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"[acq] frame {i:04d}/{n_frames - 1}  range={range_km:.1f} km")

    _encode_video(frames_dir, video_path, fps=fps)
    print(f"[done] acquisition video: {video_path}")
    return 0


if __name__ == "__main__":
    if "--" in sys.argv:
        script_args = sys.argv[sys.argv.index("--") + 1 :]
    else:
        script_args = []
    raise SystemExit(main(script_args))
