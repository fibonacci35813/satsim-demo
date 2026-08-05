"""
Scene 2a -- long-range acquisition overlay.

Wraps the raw acquisition frames (Jason-1 as a small, dim target at ~100 km,
rendered by engine/render_acquisition.py) with a sensor HUD: a starfield
backdrop, a lock-on tracking box, a range/closing-rate readout, and a magnified
optical-zoom inset so the viewer can see the small speck really is the target
satellite -- all at the true ~100 km imaging range, before the close inspection.
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demo.video_utils import ACCENT, MUTED, TEXT, draw_text, parse_resolution, write_video
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root

LOCK_COLOR = (255, 220, 80)
SEARCH_COLOR = (80, 255, 190)


def _acq_frames(run_root, preview):
    acq = run_root / "acquisition"
    for sub in (("frames_preview",) if preview else ("frames", "frames_preview")):
        d = acq / sub
        paths = sorted(glob.glob(str(d / "acq_*.png")))
        if paths:
            return paths
    raise FileNotFoundError(
        f"No acquisition frames under {acq}; run engine/render_acquisition.py first"
    )


def _starfield(size, frame_i):
    w, h = size
    bg = Image.new("RGB", size, (2, 4, 9))
    draw = ImageDraw.Draw(bg)
    rng = np.random.default_rng(4200 + frame_i)
    for _ in range(150):
        x, y = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        c = int(rng.uniform(90, 210))
        draw.point((x, y), fill=(c, c, min(255, c + 15)))
    return bg


def _composite_target(raw, bg):
    """Overlay the lit target from the black-background render onto the
    starfield, keying out the near-black space pixels."""
    src = np.asarray(raw.convert("RGB"), dtype=np.uint8)
    dst = np.asarray(bg.convert("RGB"), dtype=np.uint8)
    lum = src.mean(axis=2)
    mask = lum > 10
    out = dst.copy()
    out[mask] = src[mask]
    return Image.fromarray(out)


def _detect_target(raw, thresh=16):
    lum = np.asarray(raw.convert("RGB"), dtype=np.float32).mean(axis=2)
    ys, xs = np.where(lum > thresh)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _zoom_inset(raw, center, src_span, dst_px):
    cx, cy = center
    half = max(24, src_span)
    box = (cx - half, cy - half, cx + half, cy + half)
    crop = raw.convert("RGB").crop(box).resize((dst_px, dst_px), Image.NEAREST)
    crop = ImageEnhance.Brightness(crop).enhance(2.3)
    crop = ImageEnhance.Contrast(crop).enhance(1.15)
    return crop


def _draw_overlay(base, raw_full, out_i, n, preview):
    w, h = base.size
    draw = ImageDraw.Draw(base)
    sw, sh = raw_full.size

    bbox = _detect_target(raw_full)
    locked = bbox is not None and out_i >= max(2, int(n * 0.12))
    state = "TARGET LOCK" if locked else "SEARCHING"
    color = LOCK_COLOR if locked else SEARCH_COLOR

    u = 0.0 if n <= 1 else out_i / float(n - 1)
    range_km = 120.0 + (100.0 - 120.0) * u
    # Closing rate is a property of the encounter, not of how many frames we
    # rendered: treat the 120->100 km sweep as spanning a fixed ~180 s sim window.
    closing_mps = (120.0 - 100.0) * 1000.0 / 180.0

    center_src = None
    if bbox:
        # scale bbox from render resolution to output resolution
        sx, sy = w / sw, h / sh
        x0, y0, x1, y1 = bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy
        center_src = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
        pad = max(10, int(min(w, h) * 0.03))
        bx0, by0, bx1, by1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        if locked:
            draw.rectangle((bx0, by0, bx1, by1), outline=color, width=2)
            corner = max(8, int(min(w, h) * 0.02))
            for (px, py, dx, dy) in (
                (bx0, by0, 1, 1), (bx1, by0, -1, 1), (bx0, by1, 1, -1), (bx1, by1, -1, -1)
            ):
                draw.line((px, py, px + dx * corner, py), fill=color, width=3)
                draw.line((px, py, px, py + dy * corner), fill=color, width=3)
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            draw.line((cx - 12, cy, cx - 4, cy), fill=color, width=2)
            draw.line((cx + 4, cy, cx + 12, cy), fill=color, width=2)
            draw.line((cx, cy - 12, cx, cy - 4), fill=color, width=2)
            draw.line((cx, cy + 4, cx, cy + 12), fill=color, width=2)
        else:
            r = max(18, int(min(w, h) * 0.05))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=1)

    # Optical-zoom inset (top-right) so the small speck is legible as the target.
    if center_src is not None:
        inset_px = int(min(w, h) * (0.34 if not preview else 0.36))
        inset = _zoom_inset(raw_full, center_src, src_span=32, dst_px=inset_px)
        ix, iy = w - inset_px - 16, 92
        base.paste(inset, (ix, iy))
        draw.rectangle((ix, iy, ix + inset_px, iy + inset_px), outline=(90, 170, 220), width=2)
        idraw = ImageDraw.Draw(base)
        idraw.line((ix + inset_px // 2, iy + 6, ix + inset_px // 2, iy + 20), fill=(120, 200, 255), width=1)
        idraw.line((ix + inset_px // 2, iy + inset_px - 20, ix + inset_px // 2, iy + inset_px - 6),
                   fill=(120, 200, 255), width=1)
        draw_text(draw, (ix + 8, iy + 6), "OPTICAL ZOOM", size=13, color=(150, 200, 245), bold=True)
        draw_text(draw, (ix + 8, iy + inset_px - 22), "JASON-1", size=13, color=ACCENT, bold=True)

    # HUD text block. Kept below y=80 so the final-story title banner (which is
    # composited on top when this clip is stitched in) never covers the readouts.
    draw.rectangle((18, 84, 300, 164), outline=(38, 70, 84), width=1)
    draw_text(draw, (30, 92), state, size=24, color=color, bold=True)
    draw_text(draw, (30, 124), f"RANGE {range_km:5.1f} km", size=16, color=TEXT)
    draw_text(draw, (30, 144), f"CLOSING {closing_mps:4.0f} m/s", size=15, color=MUTED)

    if locked:
        draw_text(draw, (w // 2, int(h * 0.90)), "IMAGING TARGET AT ~100 km",
                  size=max(16, w // 46), color=ACCENT, bold=True, anchor="mm")
    return base


def make_long_range(run_id=DEFAULT_RUN_ID, output_root=None, fps=24, resolution=None, preview=False):
    run_root = resolve_run_root(run_id, output_root)
    ensure_run_tree(run_root)
    paths = _acq_frames(run_root, preview)
    size = parse_resolution(resolution) or ((854, 480) if preview else (1280, 720))

    frames = []
    n = len(paths)
    for out_i, p in enumerate(paths):
        raw_full = Image.open(p).convert("RGB")
        base = _composite_target(raw_full.resize(size, Image.BILINEAR), _starfield(size, out_i))
        base = _draw_overlay(base, raw_full, out_i, n, preview)
        frames.append(base)

    out_path = run_root / "demo" / "long_range.mp4"
    write_video(frames, out_path, fps=fps)
    print(f"long-range acquisition video -> {out_path}")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--resolution", default=None)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args(argv)
    make_long_range(
        run_id=args.run_id,
        output_root=args.output_root,
        fps=args.fps,
        resolution=args.resolution,
        preview=args.preview,
    )


if __name__ == "__main__":
    main()
