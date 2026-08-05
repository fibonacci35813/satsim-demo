"""
Create Scene 3: perception-output dashboard video from existing run frames.
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demo.video_utils import ACCENT, BG, MUTED, TEXT, draw_text, load_image, parse_resolution, write_video
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root


LEGEND = [
    ("body", (255, 51, 51)),
    ("solar panels", (51, 51, 255)),
    ("antenna/instruments", (255, 204, 51)),
    ("other", (153, 153, 153)),
]


def _frame_index(path):
    return int(Path(path).name.split("_")[1])


def _required_inputs(frames_dir):
    rgb = sorted(glob.glob(str(frames_dir / "frame_*_rgb.png")))
    if not rgb:
        raise FileNotFoundError(f"No RGB frames found in {frames_dir}; run Scene 2 render first")
    missing = []
    for p in rgb:
        stem = Path(p).name.replace("_rgb.png", "")
        for suffix, stage in [
            ("_thermal.png", "Scene 2 render"),
            ("_seg.png", "Scene 2 render"),
            ("_fused.png", "fusion"),
        ]:
            expected = frames_dir / f"{stem}{suffix}"
            if not expected.exists():
                missing.append((expected, stage))
    labels = frames_dir / "labels.json"
    if not labels.exists():
        missing.append((labels, "Scene 2 render"))
    if missing:
        details = "\n".join(f"missing {p} (generate via {stage})" for p, stage in missing[:20])
        raise FileNotFoundError(details)
    return rgb


def _draw_keypoints(img, label, src_size):
    draw = ImageDraw.Draw(img)
    sx = img.width / src_size[0]
    sy = img.height / src_size[1]
    for idx, (pt, ok) in enumerate(zip(label.get("keypoints_2d", []), label.get("keypoints_valid", []))):
        if not ok:
            continue
        x = pt[0] * sx
        y = pt[1] * sy
        r = max(3, img.width // 170)
        draw.ellipse((x - r, y - r, x + r, y + r), outline=(80, 255, 130), width=2)
        draw_text(draw, (x + r + 2, y - r), str(idx), size=max(10, img.width // 45), color=(80, 255, 130))


def _legend(img):
    draw = ImageDraw.Draw(img)
    x = 12
    y = img.height - 74
    draw.rectangle((x - 6, y - 6, x + 226, y + 62), fill=(5, 8, 14), outline=(45, 66, 82))
    for name, color in LEGEND:
        draw.rectangle((x, y + 5, x + 14, y + 19), fill=color)
        draw_text(draw, (x + 22, y + 2), name, size=12, color=TEXT)
        y += 15


def _panel(img, title, size, visible=True):
    if not visible:
        out = Image.new("RGB", size, (12, 16, 24))
    else:
        out = load_image(img, size=size)
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, out.width, 28), fill=(5, 8, 13))
    draw_text(draw, (10, 6), title, size=14, color=ACCENT, bold=True)
    return out


def _status_text(label, pnp):
    items = ["Target: Jason-1"]
    state = label.get("acquisition_state")
    if state:
        items.append(state)
    if label.get("range_m") is not None:
        items.append(f"Range {label['range_m']:.1f} m")
    if label.get("relative_velocity_mps") is not None:
        items.append(f"dR {label['relative_velocity_mps']:.3f} m/s")
    illum = label.get("illumination_state") or ("ECLIPSE" if label.get("eclipse") else "SUNLIT")
    items.append(illum)
    if label.get("valid_keypoint_count") is not None:
        items.append(f"KP {label['valid_keypoint_count']}")
    items.append("CAPTURE" if label.get("capture_frame") else "capture armed")
    if pnp is not None:
        items.append("pose valid" if pnp.get("success") else "pose unavailable")
    items.append("components segmented")
    items.append(f"F{int(label.get('frame', 0)):04d}")
    if label.get("time_s") is not None:
        items.append(f"T+{label['time_s']:.1f}s")
    return "  |  ".join(items)


def _compose(rgb_path, labels, pnp_map, size, reveal):
    w, h = size
    panel_h = int(h * 0.44)
    status_h = h - 2 * panel_h
    panel_w = w // 2
    fidx = _frame_index(rgb_path)
    stem = Path(rgb_path).name.replace("_rgb.png", "")
    frames_dir = Path(rgb_path).parent
    label = labels.get(fidx, {"frame": fidx})
    src_size = Image.open(rgb_path).size

    visible = _panel(rgb_path, "VISIBLE", (panel_w, panel_h), visible=reveal >= 1)
    thermal = _panel(frames_dir / f"{stem}_thermal.png", "THERMAL", (w - panel_w, panel_h), visible=reveal >= 2)
    fused = _panel(frames_dir / f"{stem}_fused.png", "FUSED", (panel_w, panel_h), visible=reveal >= 3)
    seg = _panel(frames_dir / f"{stem}_seg.png", "SEGMENTATION + KP", (w - panel_w, panel_h), visible=reveal >= 4)
    if reveal >= 4:
        _draw_keypoints(seg, label, src_size)
        _legend(seg)

    out = Image.new("RGB", size, BG)
    out.paste(visible, (0, 0))
    out.paste(thermal, (panel_w, 0))
    out.paste(fused, (0, panel_h))
    out.paste(seg, (panel_w, panel_h))
    draw = ImageDraw.Draw(out)
    y0 = 2 * panel_h
    draw.rectangle((0, y0, w, h), fill=(5, 8, 13))
    pnp = pnp_map.get(fidx)
    draw_text(draw, (16, y0 + 12), _status_text(label, pnp), size=15, color=TEXT)
    return out


def make_perception_outputs(run_id=DEFAULT_RUN_ID, output_root=None, fps=24,
                            resolution=None, preview=False, max_frames=None):
    run_root = resolve_run_root(run_id, output_root)
    ensure_run_tree(run_root)
    frames_dir = run_root / "relative" / "frames"
    rgb_paths = _required_inputs(frames_dir)
    with open(frames_dir / "labels.json") as f:
        labels_list = json.load(f)
    labels = {int(lb["frame"]): lb for lb in labels_list}
    pnp_path = run_root / "relative" / "perception" / "pnp_results.json"
    pnp_map = {}
    if pnp_path.exists():
        with open(pnp_path) as f:
            pnp_map = {int(r["frame"]): r for r in json.load(f)}

    size = parse_resolution(resolution) or ((960, 540) if preview else (1280, 720))
    limit = max_frames
    if preview and limit is None:
        limit = min(50, len(rgb_paths))
    selected = rgb_paths[:limit] if limit else rgb_paths
    if not selected:
        raise RuntimeError("No selected frames for perception outputs")

    frames = []
    total = len(selected)
    for i, path in enumerate(selected):
        phase = i / max(1, total - 1)
        reveal = 1
        if phase >= 0.20:
            reveal = 2
        if phase >= 0.38:
            reveal = 3
        if phase >= 0.56:
            reveal = 4
        frames.append(_compose(path, labels, pnp_map, size, reveal))

    if labels:
        captures = [p for p in selected if labels.get(_frame_index(p), {}).get("capture_frame")]
        if captures:
            for _ in range(max(8, fps // 2)):
                frames.append(_compose(captures[-1], labels, pnp_map, size, 4))

    out_path = run_root / "demo" / "perception_outputs.mp4"
    write_video(frames, out_path, fps=fps)
    print(f"perception outputs video -> {out_path}")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--resolution", default=None)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args(argv)
    make_perception_outputs(
        run_id=args.run_id,
        output_root=args.output_root,
        fps=args.fps,
        resolution=args.resolution,
        preview=args.preview,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
