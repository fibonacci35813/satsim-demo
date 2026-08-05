"""
demo/make_playback.py
=====================
Compose multi-panel playback frames and encode to inspection.mp4.

Panel layout (left to right):
  [ORBITAL VIEW] [VIS] [THERMAL] [FUSED] [SEG + KP overlay + pose axes + range]

Run after fuse_sequence.py (and optionally after PnP inference):
    python demo/make_playback.py
    python demo/make_playback.py --fps 24 --scale 0.6
"""

import os, sys, json, glob, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image, ImageDraw, ImageFont

REPO   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root

FRAMES = os.path.join(REPO, "outputs", "frames")
TRAJ   = os.path.join(REPO, "outputs", "trajectory")
OUT    = os.path.join(REPO, "outputs", "demo")

PANEL_H = 360          # height of each image panel in the composite
PANEL_W = 640          # width of each image panel
N_PANELS = 5           # orbital | vis | tir | fused | seg+overlay
BG_COLOR = (10, 15, 26)
TEXT_COLOR = (200, 220, 255)


# ── orbital overview panel ────────────────────────────────────────────────────
def _make_orbital_panel(traj_r, frame_idx, eclipse_flags, H=PANEL_H, W=PANEL_W):
    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor("#0a0f1a")
    ax.set_facecolor("#0d1424")

    r = traj_r
    ecl = np.array(eclipse_flags, dtype=bool)
    ax.plot(r[:, 1], r[:, 0], color="#3a5a8a", lw=1.2, alpha=0.7)
    if ecl.any():
        ax.plot(r[ecl, 1], r[ecl, 0], color="#1a3060", lw=3, alpha=0.5, label="eclipse")
    ax.scatter([0], [0], c="#e8a64c", s=80, marker="*", zorder=5)

    ci = min(frame_idx, len(r) - 1)
    ax.scatter([r[ci, 1]], [r[ci, 0]], c="#5ed3e0", s=60, zorder=6)

    ax.set_xlabel("y  along-track (m)", color="#8ea1c4", fontsize=7)
    ax.set_ylabel("x  radial (m)",      color="#8ea1c4", fontsize=7)
    ax.set_title("orbital view", color="#e7eefc", fontsize=8, family="monospace")
    ax.tick_params(colors="#8ea1c4", labelsize=6)
    ax.invert_xaxis()
    ax.grid(alpha=0.12)
    for sp in ax.spines.values():
        sp.set_color("#243450")

    fig.tight_layout(pad=0.4)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    return Image.fromarray(buf).resize((W, H), Image.BILINEAR)


# ── helpers ───────────────────────────────────────────────────────────────────
def _load_img(path, W=PANEL_W, H=PANEL_H):
    if not os.path.exists(path):
        img = Image.new("RGB", (W, H), (20, 20, 30))
        draw = ImageDraw.Draw(img)
        draw.text((10, H // 2), "NOT FOUND", fill=(180, 60, 60))
        return img
    return Image.open(path).convert("RGB").resize((W, H), Image.BILINEAR)


def _draw_keypoints(img_pil, kps_2d, valid, src_W=1280, src_H=720):
    """Draw keypoint circles on a (PANEL_W, PANEL_H) PIL image."""
    draw = ImageDraw.Draw(img_pil)
    sx, sy = PANEL_W / src_W, PANEL_H / src_H
    for k, (uv, v) in enumerate(zip(kps_2d, valid)):
        if not v:
            continue
        px, py = int(uv[0] * sx), int(uv[1] * sy)
        r = 4
        color = (100, 255, 100)
        draw.ellipse([px - r, py - r, px + r, py + r], outline=color, width=2)
        draw.text((px + r + 2, py - 4), str(k), fill=color)
    return img_pil


def _label_panel(img_pil, text, sub=""):
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((6, 4), text, fill=(255, 220, 60), font=font)
    if sub:
        draw.text((6, 18), sub, fill=(160, 190, 220), font=font)
    return img_pil


def _composite(panels):
    """Stack panels side by side on a dark background."""
    total_W = sum(p.width for p in panels)
    H = panels[0].height
    out = Image.new("RGB", (total_W, H), BG_COLOR)
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width
    return out


# ── main ──────────────────────────────────────────────────────────────────────
def make_playback(frames_dir=FRAMES, traj_dir=TRAJ, out_dir=OUT,
                  fps=15, scale=1.0, max_frames=None):
    os.makedirs(out_dir, exist_ok=True)
    # load trajectory for orbital view
    npz = np.load(os.path.join(traj_dir, "scenario.npz"))
    traj_r   = npz["rel_pos"]
    eclipse  = npz["eclipse"].astype(bool)
    ranges   = npz["ranges"]

    # load labels
    labels_path = os.path.join(frames_dir, "labels.json")
    labels = []
    if os.path.exists(labels_path):
        with open(labels_path) as f:
            labels = json.load(f)
    label_map = {l["frame"]: l for l in labels}

    rgb_paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*_rgb.png")))
    if not rgb_paths:
        print("No rendered frames found — run render_sequence.py first.")
        return

    N = len(rgb_paths) if max_frames is None else min(max_frames, len(rgb_paths))
    PH = int(PANEL_H * scale)
    PW = int(PANEL_W * scale)

    composite_paths = []
    for i, rgb_path in enumerate(rgb_paths[:N]):
        stem  = os.path.basename(rgb_path).replace("_rgb.png", "")
        fidx  = int(stem.split("_")[1])
        lb    = label_map.get(fidx, {})
        ecl   = bool(eclipse[fidx]) if fidx < len(eclipse) else False
        rng   = float(ranges[fidx]) if fidx < len(ranges) else 0.0

        # ── 5 panels ──
        orb_panel  = _make_orbital_panel(traj_r, fidx, eclipse, H=PH, W=PW)
        vis_panel  = _load_img(rgb_path, PW, PH)
        tir_path   = os.path.join(frames_dir, stem + "_thermal.png")
        tir_panel  = _load_img(tir_path, PW, PH)
        fuse_path  = os.path.join(frames_dir, stem + "_fused.png")
        fuse_panel = _load_img(fuse_path, PW, PH)
        seg_path   = os.path.join(frames_dir, stem + "_seg.png")
        seg_panel  = _load_img(seg_path, PW, PH)

        # draw keypoints on seg panel
        if lb.get("keypoints_2d"):
            kps   = lb["keypoints_2d"]
            valid = lb["keypoints_valid"]
            _draw_keypoints(seg_panel, kps, valid)

        # label each panel
        _label_panel(orb_panel, "ORBITAL", f"range={rng:.1f}m")
        _label_panel(vis_panel, "VIS", "ECLIPSE" if ecl else "")
        _label_panel(tir_panel, "THERMAL", f"f{fidx:04d}")
        _label_panel(fuse_panel, "FUSED")
        _label_panel(seg_panel, "SEG+KP")

        comp = _composite([orb_panel, vis_panel, tir_panel, fuse_panel, seg_panel])

        # range readout bar
        draw = ImageDraw.Draw(comp)
        bar_x = comp.width - 160
        bar_y = comp.height - 22
        draw.text((bar_x, bar_y), f"RANGE: {rng:6.1f} m", fill=(100, 255, 180))
        if ecl:
            draw.text((bar_x, bar_y - 14), "◉ ECLIPSE", fill=(80, 140, 255))

        out_path = os.path.join(out_dir, f"composite_{fidx:04d}.png")
        comp.save(out_path)
        composite_paths.append(out_path)

        if i % 20 == 0:
            print(f"  composed {i+1}/{N}  {stem}  range={rng:.1f}m  eclipse={ecl}")

    # encode video
    video_path = os.path.join(out_dir, "inspection.mp4")
    try:
        import cv2
        sample = np.array(Image.open(composite_paths[0]))
        h, w = sample.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
        for p in composite_paths:
            frame = cv2.cvtColor(np.array(Image.open(p)), cv2.COLOR_RGB2BGR)
            vw.write(frame)
        vw.release()
        print(f"\nVideo  →  {video_path}")
    except ImportError:
        print("\ncv2 not installed — skipping video encoding.")
        print(f"Composite PNGs are in {out_dir}")

    print(f"Done.  {len(composite_paths)} composite frames.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps",        type=int,   default=15)
    ap.add_argument("--scale",      type=float, default=1.0)
    ap.add_argument("--max-frames", type=int,   default=None)
    ap.add_argument("--frames",     type=str,   default=None)
    ap.add_argument("--traj-dir",   type=str,   default=None)
    ap.add_argument("--out-dir",    type=str,   default=None)
    ap.add_argument("--run-id",     default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--legacy-output", action="store_true")
    args = ap.parse_args()
    if args.legacy_output:
        frames_dir = args.frames or FRAMES
        traj_dir = args.traj_dir or TRAJ
        out_dir = args.out_dir or OUT
    else:
        run_root = resolve_run_root(args.run_id, args.output_root)
        ensure_run_tree(run_root)
        frames_dir = args.frames or os.path.join(run_root, "relative", "frames")
        traj_dir = args.traj_dir or os.path.join(run_root, "relative", "trajectory")
        out_dir = args.out_dir or os.path.join(run_root, "demo")
    make_playback(fps=args.fps, scale=args.scale, max_frames=args.max_frames,
                  frames_dir=frames_dir, traj_dir=traj_dir, out_dir=out_dir)
