"""
Compose the final three-scene story video from existing run outputs.
"""

import argparse
import glob
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demo.video_utils import ACCENT, BG, MUTED, TEXT, cover, draw_text, load_image, parse_resolution, read_video_frames, write_video
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root, stage_paths


def _card(size, title, subtitle=None, seconds=1.5, fps=24):
    frames = []
    for _ in range(max(1, int(seconds * fps))):
        img = Image.new("RGB", size, BG)
        draw = ImageDraw.Draw(img)
        draw_text(draw, (size[0] // 2, int(size[1] * 0.44)), title, size=max(28, size[0] // 30),
                  color=TEXT, bold=True, anchor="mm")
        if subtitle:
            draw_text(draw, (size[0] // 2, int(size[1] * 0.53)), subtitle, size=max(16, size[0] // 58),
                      color=MUTED, anchor="mm")
        frames.append(img)
    return frames


def _overlay(frames, title, lines=None):
    out = []
    for img in frames:
        frame = img.copy()
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, frame.width, 70), fill=(0, 0, 0))
        draw_text(draw, (18, 16), title, size=22, color=ACCENT, bold=True)
        if lines:
            draw_text(draw, (18, 44), "  |  ".join(lines), size=14, color=TEXT)
        out.append(frame)
    return out


def _fit_frames(frames, count):
    if not frames:
        return []
    if len(frames) == count:
        return frames
    if len(frames) > count:
        idxs = [round(i * (len(frames) - 1) / max(1, count - 1)) for i in range(count)]
        return [frames[int(i)] for i in idxs]
    out = []
    for i in range(count):
        out.append(frames[min(len(frames) - 1, i)])
    return out


def _transition(a, b, frames=12):
    if not a or not b:
        return []
    out = []
    last = a[-1]
    first = b[0]
    for i in range(frames):
        alpha = (i + 1) / float(frames + 1)
        out.append(Image.blend(last, first, alpha))
    return out


def _validate_inputs(run_root, preview=False):
    paths = stage_paths(run_root)
    overview = paths["overview_video"]
    if preview and not overview.exists() and paths["overview_preview_video"].exists():
        overview = paths["overview_preview_video"]
    required = [
        (overview, "Scene 1: blender --background --python engine/render_overview.py -- --run-id <run_id>"),
        (paths["acquisition_video"], "Scene 2a: blender --background --python engine/render_acquisition.py -- --run-id <run_id>  &&  python demo/make_long_range.py --run-id <run_id>"),
        (paths["camera_pov_video"], "Scene 2b: python demo/make_camera_pov.py --run-id <run_id>"),
        (paths["perception_outputs_video"], "Scene 3: python demo/make_perception_outputs.py --run-id <run_id>"),
    ]
    missing = [(p, cmd) for p, cmd in required if not Path(p).exists()]
    if missing:
        details = "\n".join(f"missing {p}\n  generate with: {cmd}" for p, cmd in missing)
        raise FileNotFoundError(details)
    return overview, paths["acquisition_video"], paths["camera_pov_video"], paths["perception_outputs_video"]


def _thumbnail(run_root, size=(1280, 720), preview=False):
    paths = stage_paths(run_root)
    overview_video = paths["overview_video"]
    if preview and not overview_video.exists():
        overview_video = paths["overview_preview_video"]
    base_frames = read_video_frames(overview_video, size, max_frames=1)
    img = base_frames[0] if base_frames else Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, size[0], size[1]), outline=(255, 255, 255), width=1)
    draw.rectangle((0, 0, size[0], 96), fill=(0, 0, 0))
    draw_text(draw, (34, 26), "MULTIMODAL IN-ORBIT ASSET CHARACTERISATION",
              size=28, color=TEXT, bold=True)

    frames_dir = run_root / "relative" / "frames"
    rgb = sorted(glob.glob(str(frames_dir / "frame_*_rgb.png")))
    thermal = sorted(glob.glob(str(frames_dir / "frame_*_thermal.png")))
    if rgb:
        panel = cover(Image.open(rgb[min(len(rgb) - 1, len(rgb) // 2)]).convert("RGB"), (420, 236))
        img.paste(panel, (size[0] - 460, 132))
        draw.rectangle((size[0] - 460, 132, size[0] - 40, 368), outline=ACCENT, width=2)
        draw_text(draw, (size[0] - 450, 142), "INSPECTOR CAMERA", size=16, color=ACCENT, bold=True)
    if thermal:
        panel = cover(Image.open(thermal[min(len(thermal) - 1, len(thermal) // 2)]).convert("RGB"), (210, 118))
        img.paste(panel, (size[0] - 460, 392))
        draw.rectangle((size[0] - 460, 392, size[0] - 250, 510), outline=(120, 170, 255), width=2)
        draw_text(draw, (size[0] - 450, 402), "THERMAL", size=14, color=(120, 170, 255), bold=True)
    fused = sorted(glob.glob(str(frames_dir / "frame_*_fused.png")))
    if fused:
        panel = cover(Image.open(fused[min(len(fused) - 1, len(fused) // 2)]).convert("RGB"), (210, 118))
        img.paste(panel, (size[0] - 230, 392))
        draw.rectangle((size[0] - 230, 392, size[0] - 20, 510), outline=(80, 255, 190), width=2)
        draw_text(draw, (size[0] - 220, 402), "FUSED", size=14, color=(80, 255, 190), bold=True)
    out = paths["thumbnail"]
    img.save(out)
    return out


def make_final_story(run_id=DEFAULT_RUN_ID, output_root=None, fps=24, resolution=None,
                     overview_duration=8.0, camera_duration=8.0, outputs_duration=8.0,
                     preview=False, no_audio=True, force=False):
    run_root = resolve_run_root(run_id, output_root)
    ensure_run_tree(run_root)
    paths = stage_paths(run_root)
    out_path = paths["final_story_preview_video"] if preview else paths["final_story_video"]
    if out_path.exists() and not force:
        print(f"[skip] final story exists: {out_path}")
        thumb = _thumbnail(run_root, size=parse_resolution(resolution) or (1280, 720), preview=preview)
        print(f"thumbnail -> {thumb}")
        return out_path

    overview_video, acq_video, camera_video, outputs_video = _validate_inputs(run_root, preview=preview)
    size = parse_resolution(resolution) or ((960, 540) if preview else (1280, 720))
    acq_duration = 6.0
    if preview:
        overview_duration = min(overview_duration, 4.0)
        acq_duration = min(acq_duration, 3.0)
        camera_duration = min(camera_duration, 4.0)
        outputs_duration = min(outputs_duration, 4.5)

    overview = _fit_frames(read_video_frames(overview_video, size), int(overview_duration * fps))
    acquisition = _fit_frames(read_video_frames(acq_video, size), int(acq_duration * fps))
    camera = _fit_frames(read_video_frames(camera_video, size), int(camera_duration * fps))
    outputs = _fit_frames(read_video_frames(outputs_video, size), int(outputs_duration * fps))

    overview = _overlay(
        overview,
        "EARTH-CENTRED ORBITAL GEOMETRY",
        ["JASON-1 - 550 km / 53 deg", "INSPECTOR - 510 km / 97.4 deg", "CONJUNCTION AT ~100 km"],
    )
    acquisition = _overlay(
        acquisition,
        "LONG-RANGE ACQUISITION",
        ["target detect at ~100 km", "narrow-FOV optical", "track lock"],
    )
    camera = _overlay(camera, "CLOSE INSPECTION - INSPECTOR CAMERA", ["approach", "tracking", "capture"])
    outputs = _overlay(outputs, "PERCEPTION OUTPUTS", ["visible", "thermal", "fusion", "segmentation", "keypoints", "pose if valid"])

    frames = []
    frames += _card(size, "MULTIMODAL IN-ORBIT ASSET CHARACTERISATION",
                    "Orbital conjunction -> long-range acquisition -> close inspection -> perception outputs",
                    seconds=1.8 if not preview else 1.0, fps=fps)
    frames += overview
    frames += _transition(overview, acquisition, frames=max(6, fps // 2))
    frames += acquisition
    frames += _transition(acquisition, camera, frames=max(6, fps // 2))
    frames += camera
    frames += _card(size, "MULTIMODAL CAPTURE COMPLETE", None,
                    seconds=1.0 if not preview else 0.6, fps=fps)
    frames += _transition(camera, outputs, frames=max(6, fps // 2))
    frames += outputs
    frames += _card(
        size,
        "RESULT SUMMARY",
        "Detected at ~100 km | close-range imagery captured | components segmented | keypoints identified | pose estimated where valid",
        seconds=2.0 if not preview else 1.0,
        fps=fps,
    )

    write_video(frames, out_path, fps=fps)
    thumb = _thumbnail(run_root, size=size, preview=preview)
    print(f"final story -> {out_path}")
    print(f"thumbnail -> {thumb}")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--resolution", default=None)
    ap.add_argument("--overview-duration", type=float, default=8.0)
    ap.add_argument("--camera-duration", type=float, default=8.0)
    ap.add_argument("--outputs-duration", type=float, default=8.0)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    make_final_story(
        run_id=args.run_id,
        output_root=args.output_root,
        fps=args.fps,
        resolution=args.resolution,
        overview_duration=args.overview_duration,
        camera_duration=args.camera_duration,
        outputs_duration=args.outputs_duration,
        preview=args.preview,
        no_audio=args.no_audio,
        force=args.force,
    )


if __name__ == "__main__":
    main()
