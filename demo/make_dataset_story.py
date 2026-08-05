"""
Two-part demo video:

  PART 1 -- in-orbit inspection pipeline
    * orbital encounter (overview: inspector + target in their orbits)
    * target capture (long-range acquisition + close inspection)
    * multi-modal sensing: VISIBLE | THERMAL | SEGMENTATION  (no fused frames)

  PART 2 -- synthetic-data engine
    * a diverse, domain-randomized dataset of VISIBLE + SEGMENTATION MASK pairs
      (thermal omitted here), motivating why diversity matters for robust
      perception.

Reuses existing render outputs; writes a single new mp4. Nothing else is
modified.

Run:
    python demo/make_dataset_story.py --run-id jason_dual_scene_full_v1 \
        --dataset-id demo
"""

import argparse
import glob
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demo.video_utils import (ACCENT, BG, MUTED, TEXT, contain, draw_text,
                              read_video_frames, write_video)
from orchestrator.run_paths import resolve_run_root

BLUE = (120, 180, 255)
GREEN = (90, 235, 150)


# ── generic building blocks ───────────────────────────────────────────────────
def _card(size, title, subtitle=None, kicker=None, seconds=2.0, fps=24):
    frames = []
    w, h = size
    for _ in range(max(1, int(seconds * fps))):
        img = Image.new("RGB", size, BG)
        d = ImageDraw.Draw(img)
        if kicker:
            draw_text(d, (w // 2, int(h * 0.36)), kicker, size=max(15, w // 60),
                      color=ACCENT, bold=True, anchor="mm")
        draw_text(d, (w // 2, int(h * 0.47)), title, size=max(30, w // 26),
                  color=TEXT, bold=True, anchor="mm")
        if subtitle:
            draw_text(d, (w // 2, int(h * 0.57)), subtitle, size=max(16, w // 52),
                      color=MUTED, anchor="mm")
        frames.append(img)
    return frames


def _banner(frames, title, lines=None, color=ACCENT):
    out = []
    for img in frames:
        f = img.copy()
        d = ImageDraw.Draw(f)
        d.rectangle((0, 0, f.width, 64), fill=(0, 0, 0))
        draw_text(d, (16, 12), title, size=22, color=color, bold=True)
        if lines:
            draw_text(d, (16, 40), "   ".join(lines), size=14, color=TEXT)
        out.append(f)
    return out


def _fit(frames, count):
    if not frames:
        return []
    if len(frames) >= count:
        idx = [round(i * (len(frames) - 1) / max(1, count - 1)) for i in range(count)]
        return [frames[i] for i in idx]
    return frames + [frames[-1]] * (count - len(frames))


def _crossfade(a, b, n=10):
    if not a or not b:
        return []
    return [Image.blend(a[-1], b[0], (i + 1) / (n + 1)) for i in range(n)]


def _labeled_panel(canvas, box, img_path, title, color):
    x0, y0, pw, ph = box
    lab_h = 30
    inner = contain(Image.open(img_path).convert("RGB"), (pw, ph - lab_h))
    canvas.paste(inner, (x0 + (pw - inner.width) // 2, y0 + lab_h + (ph - lab_h - inner.height) // 2))
    d = ImageDraw.Draw(canvas)
    d.rectangle((x0, y0, x0 + pw, y0 + lab_h), fill=(0, 0, 0))
    draw_text(d, (x0 + 10, y0 + 6), title, size=18, color=color, bold=True)


# ── PART 1: multi-modal sensing triptych (visible|thermal|seg) ────────────────
def _sensing_frames(run_root, size, indices, fps):
    frames_dir = run_root / "relative" / "frames"
    out = []
    for idx in indices:
        stem = f"frame_{idx:04d}"
        if not (frames_dir / f"{stem}_rgb.png").exists():
            continue
        w, h = size
        canvas = Image.new("RGB", size, BG)
        pw = w // 3
        _labeled_panel(canvas, (0, 0, pw, h), frames_dir / f"{stem}_rgb.png", "VISIBLE", TEXT)
        _labeled_panel(canvas, (pw, 0, pw, h), frames_dir / f"{stem}_thermal.png", "THERMAL", BLUE)
        _labeled_panel(canvas, (2 * pw, 0, w - 2 * pw, h), frames_dir / f"{stem}_seg.png", "SEGMENTATION", GREEN)
        out.append(canvas)
    return out


# ── PART 2: synthetic dataset (visible + mask), diversity ─────────────────────
def _pick_diverse(labels, n):
    by_bg = {}
    for r in labels:
        by_bg.setdefault(r["sensor"]["background"], []).append(r)
    for v in by_bg.values():
        v.sort(key=lambda r: r["geometry"]["distance_m"])
    picked, keys = [], list(by_bg.keys())
    i = 0
    while len(picked) < n and any(by_bg.values()):
        b = keys[i % len(keys)]
        if by_bg[b]:
            picked.append(by_bg[b].pop(len(by_bg[b]) // 2))
        i += 1
    return picked[:n]


def _grid_fill(ds_root, labels, size, cols, rows, fps, seconds, thumb_src="images", ext="jpg"):
    """Progressive-reveal grid of visible frames to convey dataset scale/diversity."""
    w, h = size
    header = 64
    cell_w, cell_h = w // cols, (h - header) // rows
    slots = _pick_diverse(labels, cols * rows)
    thumbs = []
    for r in slots:
        p = ds_root / thumb_src / f"{r['stem']}.{ext}"
        thumbs.append((contain(Image.open(p).convert("RGB"), (cell_w - 6, cell_h - 6)), r))
    total = int(seconds * fps)
    out = []
    for f in range(total):
        reveal = int(round((f + 1) / total * len(thumbs)))
        canvas = Image.new("RGB", size, BG)
        d = ImageDraw.Draw(canvas)
        d.rectangle((0, 0, w, header), fill=(0, 0, 0))
        draw_text(d, (16, 10), "SYNTHETIC DATASET", size=22, color=ACCENT, bold=True)
        draw_text(d, (16, 38), f"{reveal} of {len(labels)} domain-randomized samples", size=15, color=TEXT)
        for i in range(reveal):
            th, _ = thumbs[i]
            c, rr = i % cols, i // cols
            x = c * cell_w + (cell_w - th.width) // 2
            y = header + rr * cell_h + (cell_h - th.height) // 2
            canvas.paste(th, (x, y))
        out.append(canvas)
    return out


def _hero_pairs(ds_root, labels, size, fps, seconds_each):
    """VISIBLE + MASK pairs with a diversity callout, no thermal."""
    # choose 4 samples spanning conditions: close sunlit, earth bg, eclipse, clipped
    def find(pred, fallback):
        for r in labels:
            if pred(r):
                return r
        return fallback
    def _clipped(r):
        b = r["segmentation"]["bbox_xyxy"]
        if not b:
            return False
        w = r["intrinsics"]["width"]; h = r["intrinsics"]["height"]
        return (b[0] <= 1 or b[1] <= 1 or b[2] >= w - 2 or b[3] >= h - 2) \
            and r["segmentation"]["fill_fraction"] > 0.06

    close = max((r for r in labels if not r["illumination"]["eclipse"]
                 and r["sensor"]["background"] in ("black", "stars")),
                key=lambda r: r["segmentation"]["fill_fraction"], default=labels[0])
    earth = find(lambda r: r["sensor"]["background"] in ("full_earth", "earth_limb")
                 and r["segmentation"]["fill_fraction"] > 0.08, close)
    clipped = find(_clipped, close)
    ecl = find(lambda r: r["illumination"]["eclipse"] and r["segmentation"]["fill_fraction"] > 0.05, close)
    picks = [close, earth, clipped, ecl]

    w, h = size
    pw = w // 2
    out = []
    for r in picks:
        canvas = Image.new("RGB", size, BG)
        _labeled_panel(canvas, (0, 0, pw, h - 70), ds_root / "images" / f"{r['stem']}.jpg", "VISIBLE", TEXT)
        _labeled_panel(canvas, (pw, 0, w - pw, h - 70), ds_root / "masks" / f"{r['stem']}.png", "SEGMENTATION MASK", GREEN)
        d = ImageDraw.Draw(canvas)
        d.rectangle((0, h - 70, w, h), fill=(0, 0, 0))
        g = r["geometry"]
        callout = (f"distance {g['distance_m']:.0f} m    phase {g['phase_angle_deg']:.0f} deg    "
                   f"background {r['sensor']['background']}    "
                   f"{'ECLIPSE' if r['illumination']['eclipse'] else 'sunlit'}    "
                   f"keypoints visible {r['num_keypoints_visible']}/10")
        draw_text(d, (16, h - 58), "ONE SAMPLE, FULLY LABELLED", size=17, color=ACCENT, bold=True)
        draw_text(d, (16, h - 32), callout, size=15, color=TEXT)
        out += [canvas] * int(seconds_each * fps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="jason_dual_scene_full_v1")
    ap.add_argument("--dataset-id", default="demo")
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--datagen-root", default=str(REPO / "outputs" / "datagen"))
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--resolution", default="1280x720")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    w, h = (int(x) for x in args.resolution.lower().split("x"))
    size = (w, h)
    fps = args.fps
    run_root = resolve_run_root(args.run_id, args.output_root)
    ds_root = Path(args.datagen_root) / args.dataset_id
    labels = [json.loads(l) for l in open(ds_root / "labels.jsonl")]

    overview = run_root / "overview" / "orbital_overview.mp4"
    long_range = run_root / "demo" / "long_range.mp4"
    camera_pov = run_root / "demo" / "camera_pov.mp4"

    seq = []
    # title
    seq += _card(size, "IN-ORBIT INSPECTION & SYNTHETIC DATA",
                 "from an orbital encounter to a diverse labelled dataset",
                 kicker="SPACE-DOMAIN AWARENESS DEMO", seconds=2.4, fps=fps)

    # ── PART 1 ──
    seq += _card(size, "The Inspection Pipeline", kicker="PART 1", seconds=1.8, fps=fps)

    ov = _banner(_fit(read_video_frames(overview, size), int(6.0 * fps)),
                 "1 · ORBITAL ENCOUNTER", ["inspector + target on their own orbits", "conjunction at ~100 km"])
    lr = _banner(_fit(read_video_frames(long_range, size), int(4.0 * fps)),
                 "2 · TARGET CAPTURE", ["long-range acquisition at ~100 km"])
    cp = _banner(_fit(read_video_frames(camera_pov, size), int(5.0 * fps)),
                 "2 · TARGET CAPTURE", ["close inspection - inspector camera"])
    sensing = _banner(_sensing_frames(run_root, size, list(range(196, 262, 2)), fps),
                      "3 · MULTI-MODAL SENSING", ["visible", "thermal", "segmentation"], color=ACCENT)
    sensing = _fit(sensing, int(5.0 * fps))

    seq += ov
    seq += _crossfade(ov, lr, fps // 2)
    seq += lr
    seq += _crossfade(lr, cp, fps // 2)
    seq += cp
    seq += _crossfade(cp, sensing, fps // 2)
    seq += sensing

    # ── PART 2 ──
    part2 = _card(size, "Why Synthetic Data?", "diversity drives robust perception",
                  kicker="PART 2", seconds=2.6, fps=fps)
    seq += _crossfade(sensing, part2, fps // 2)
    seq += part2
    seq += _card(size, "One asset, endless conditions",
                 "randomized viewpoint · distance · lighting · phase · background · occlusion",
                 seconds=2.2, fps=fps)
    grid = _grid_fill(ds_root, labels, size, cols=6, rows=4, fps=fps, seconds=5.0)
    seq += grid
    seq += _hero_pairs(ds_root, labels, size, fps, seconds_each=2.2)
    seq += _card(size, f"{len(labels)} labelled multi-modal samples",
                 "visible + segmentation + thermal, with pose & keypoints - reproducible & scalable",
                 kicker="SYNTHETIC DATA ENGINE", seconds=2.6, fps=fps)

    out_path = Path(args.out) if args.out else run_root / "demo" / "pipeline_and_dataset_story.mp4"
    write_video(seq, out_path, fps=fps)
    print(f"story video -> {out_path}  ({len(seq)} frames, {len(seq) / fps:.1f}s)")


if __name__ == "__main__":
    main()
