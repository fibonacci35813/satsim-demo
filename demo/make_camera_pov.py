"""
Create Scene 2: inspector camera POV video with tracking overlays.

Raw RGB/thermal/segmentation/fused frames are not modified.
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demo.video_utils import ACCENT, BG, MUTED, TEXT, draw_text, load_image, parse_resolution, write_video
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root


def _load_scene_cfg():
    with open(REPO / "config" / "scene.yaml") as f:
        return yaml.safe_load(f)


def _frame_index(path):
    return int(Path(path).name.split("_")[1])


def _select_frames(frames_dir, max_frames=None, preview=False, label_map=None, start_range_m=130.0):
    paths = sorted(glob.glob(str(Path(frames_dir) / "frame_*_rgb.png")))
    if not paths:
        raise FileNotFoundError(f"No RGB frames found in {frames_dir}; run relative render first")
    # Skip the far approach where the target is only a few pixels: start once the
    # inspector is within start_range_m so Jason reads as an actual satellite that
    # grows into a close-up. With the inspector headlight every remaining frame is
    # lit (through tumble and eclipse), so the whole window is usable.
    if label_map:
        kept = [p for p in paths if float(label_map.get(_frame_index(p), {}).get("range_m", 0.0)) <= start_range_m]
        if kept:
            paths = kept
    limit = max_frames
    if preview and limit is None:
        limit = min(60, len(paths))
    return paths[:limit] if limit else paths


def _background(size, cfg, frame_i):
    w, h = size
    bg = Image.new("RGB", size, (2, 4, 10))
    draw = ImageDraw.Draw(bg)
    density = float(cfg.get("star_density", 0.20))
    rng = np.random.default_rng(1000 + frame_i)
    for _ in range(int(260 * density)):
        x = int(rng.uniform(0, w))
        y = int(rng.uniform(0, h))
        c = int(rng.uniform(120, 230))
        draw.point((x, y), fill=(c, c, min(255, c + 20)))

    cx = int(float(cfg.get("earth_limb_position", [0.5, 0.82])[0]) * w)
    cy = int(float(cfg.get("earth_limb_position", [0.5, 0.82])[1]) * h)
    scale = float(cfg.get("earth_limb_scale", 1.10))
    radius = int(max(w, h) * scale)
    brightness = float(cfg.get("brightness", 0.45))
    earth = tuple(int(v * brightness) for v in (40, 112, 185))
    edge = tuple(min(255, int(v * (brightness + 0.20))) for v in (90, 170, 255))
    box = (cx - radius, cy - radius // 3, cx + radius, cy + radius + radius // 2)
    draw.ellipse(box, fill=earth, outline=edge, width=max(2, w // 220))
    return bg


def _composite_cinematic_background(rgb, cfg, frame_i):
    bg = _background(rgb.size, cfg, frame_i)
    src = np.asarray(rgb.convert("RGB"), dtype=np.uint8)
    dst = np.asarray(bg, dtype=np.uint8)
    lum = src.mean(axis=2)
    mask = lum < 8
    out = src.copy()
    out[mask] = dst[mask]
    return Image.fromarray(out)


def _draw_reticle(draw, size):
    w, h = size
    cx, cy = w // 2, h // 2
    r1, r2 = int(min(w, h) * 0.055), int(min(w, h) * 0.095)
    color = (80, 255, 190)
    draw.ellipse((cx - r1, cy - r1, cx + r1, cy + r1), outline=color, width=2)
    draw.ellipse((cx - r2, cy - r2, cx + r2, cy + r2), outline=(50, 160, 135), width=1)
    gap = int(min(w, h) * 0.025)
    arm = int(min(w, h) * 0.12)
    draw.line((cx - arm, cy, cx - gap, cy), fill=color, width=2)
    draw.line((cx + gap, cy, cx + arm, cy), fill=color, width=2)
    draw.line((cx, cy - arm, cx, cy - gap), fill=color, width=2)
    draw.line((cx, cy + gap, cx, cy + arm), fill=color, width=2)


def _scale_point(pt, src_size, dst_size):
    if pt is None:
        return None
    return [pt[0] * dst_size[0] / src_size[0], pt[1] * dst_size[1] / src_size[1]]


def _draw_overlay(img, label, src_size, flash_left=0):
    draw = ImageDraw.Draw(img)
    w, h = img.size
    _draw_reticle(draw, img.size)

    bbox = label.get("target_bbox_xyxy")
    if bbox:
        p0 = _scale_point([bbox[0], bbox[1]], src_size, img.size)
        p1 = _scale_point([bbox[2], bbox[3]], src_size, img.size)
        bw = abs(p1[0] - p0[0])
        bh = abs(p1[1] - p0[1])
        # Draw the lock box only when it is a sane size. At very close range the
        # target's lit bbox can span almost the whole frame, and a box hard against
        # the edges reads as a glitch -- there the centre reticle carries the lock.
        if bw <= 0.9 * w and bh <= 0.9 * h and bw > 12 and bh > 12:
            x0 = max(2, min(w - 2, p0[0]))
            y0 = max(2, min(h - 2, p0[1]))
            x1 = max(2, min(w - 2, p1[0]))
            y1 = max(2, min(h - 2, p1[1]))
            draw.rectangle((x0, y0, x1, y1), outline=(255, 220, 80), width=2)
    center = _scale_point(label.get("target_center_px"), src_size, img.size)
    if center:
        x, y = center
        draw.line((x - 8, y, x + 8, y), fill=(255, 230, 80), width=2)
        draw.line((x, y - 8, x, y + 8), fill=(255, 230, 80), width=2)

    state = label.get("acquisition_state", "SEARCHING")
    color = (255, 220, 80) if state == "CAPTURE" else (80, 255, 190)
    draw.rectangle((18, 16, 260, 82), outline=(38, 70, 84), width=1)
    draw_text(draw, (30, 24), state, size=24, color=color, bold=True)
    rng = label.get("range_m")
    rv = label.get("relative_velocity_mps")
    illum = label.get("illumination_state") or ("ECLIPSE" if label.get("eclipse") else "SUNLIT")
    draw_text(draw, (30, 54), f"R {rng:.1f} m" if rng is not None else "R --", size=15, color=TEXT)
    if rv is not None:
        draw_text(draw, (132, 54), f"dR {rv:.3f} m/s", size=15, color=MUTED)

    frame = label.get("frame", 0)
    time_s = label.get("time_s", 0.0)
    draw_text(draw, (w - 210, 24), f"F{frame:04d}  T+{time_s:.1f}s", size=16, color=TEXT)
    draw_text(draw, (w - 210, 48), illum, size=16, color=ACCENT if illum == "SUNLIT" else (120, 170, 255))

    if label.get("capture_frame") or flash_left > 0:
        draw.rectangle((0, 0, w - 1, h - 1), outline=(255, 240, 140), width=8)
        draw_text(draw, (w // 2, int(h * 0.14)), "CAPTURE", size=36, color=(255, 240, 140),
                  bold=True, anchor="mm")
    return img


def make_camera_pov(run_id=DEFAULT_RUN_ID, output_root=None, fps=24, resolution=None,
                    preview=False, max_frames=None, no_background=False, no_overlays=False):
    run_root = resolve_run_root(run_id, output_root)
    ensure_run_tree(run_root)
    frames_dir = run_root / "relative" / "frames"
    labels_path = frames_dir / "labels.json"
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing labels: {labels_path}; run Scene 2 rendering first")
    with open(labels_path) as f:
        labels = json.load(f)
    label_map = {int(lb["frame"]): lb for lb in labels}
    rgb_paths = _select_frames(frames_dir, max_frames=max_frames, preview=preview, label_map=label_map)
    cfg = _load_scene_cfg()
    bg_cfg = cfg.get("cinematic_background", {})
    capture_cfg = cfg.get("capture", {})
    flash_len = int(capture_cfg.get("flash_duration_frames", 3))
    output_size = parse_resolution(resolution) or tuple(cfg.get("resolution", [1280, 720]))
    if preview:
        output_size = parse_resolution(resolution) or (854, 480)

    frames = []
    flash_until = -1
    for out_i, path in enumerate(rgb_paths):
        idx = _frame_index(path)
        raw = Image.open(path).convert("RGB")
        src_size = raw.size
        img = raw.resize(output_size, Image.BILINEAR)
        label = label_map.get(idx, {"frame": idx})
        if (
            not no_background
            and bg_cfg.get("enabled", True)
            and bg_cfg.get("apply_to", {}).get("rgb_overlay_video", True)
        ):
            img = _composite_cinematic_background(img, bg_cfg, out_i)
        if label.get("capture_frame"):
            flash_until = out_i + flash_len
        if not no_overlays:
            img = _draw_overlay(img, label, src_size, flash_left=max(0, flash_until - out_i))
        frames.append(img)

    out_path = run_root / "demo" / "camera_pov.mp4"
    write_video(frames, out_path, fps=fps)
    print(f"camera POV video -> {out_path}")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--resolution", default=None)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-background", action="store_true")
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args(argv)
    make_camera_pov(
        run_id=args.run_id,
        output_root=args.output_root,
        fps=args.fps,
        resolution=args.resolution,
        preview=args.preview,
        max_frames=args.max_frames,
        no_background=args.no_background,
        no_overlays=args.no_overlays,
    )


if __name__ == "__main__":
    main()
