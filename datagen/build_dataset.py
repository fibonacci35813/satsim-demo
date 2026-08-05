"""
Synthetic-data engine -- driver.

Runs the two stages end to end and writes a contact sheet + dataset manifest:

    1. Blender  : datagen/render_samples.py   (clean renders + geometry labels)
    2. CPython  : datagen/sensor_effects.py    (backgrounds + sensor effects + labels)

Everything lands in a NEW folder, isolated from the demo pipeline:

    outputs/datagen/<dataset-id>/
        raw/{rgb,seg,thermal}/     clean Blender renders (RGBA / masks)
        images/<stem>.jpg          final visible frames
        thermal/<stem>.png         final thermal frames
        masks/<stem>.png           ground-truth component segmentation
        labels.jsonl               one JSON record per sample (geometry + sensor)
        contact_sheet.png          quick visual overview
        dataset_manifest.json

Run:  python datagen/build_dataset.py --dataset-id demo --num-samples 24
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _blender():
    return os.environ.get("BLENDER", "blender")


def _contact_sheet(ds_root, cols=4, thumb=320):
    import cv2
    import numpy as np

    labels = [json.loads(l) for l in open(ds_root / "labels.jsonl")]
    if not labels:
        return None
    tiles = []
    for rec in labels:
        stem = rec["stem"]
        img = cv2.imread(str(ds_root / "images" / f"{stem}.jpg"))
        if img is None:
            continue
        h, w = img.shape[:2]
        s = thumb / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        canvas = np.zeros((thumb, thumb, 3), np.uint8)
        y0 = (thumb - img.shape[0]) // 2; x0 = (thumb - img.shape[1]) // 2
        canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        g = rec["geometry"]
        txt = [f"{stem}  d={g['distance_m']:.0f}m",
               f"phase {g['phase_angle_deg']:.0f}  bg {rec['sensor']['background']}",
               f"kpvis {rec['num_keypoints_visible']}  ecl {int(rec['illumination']['eclipse'])}"]
        for k, t in enumerate(txt):
            cv2.putText(canvas, t, (6, 16 + 15 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 255, 180), 1, cv2.LINE_AA)
        tiles.append(canvas)
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * thumb, cols * thumb, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * thumb:(r + 1) * thumb, c * thumb:(c + 1) * thumb] = t
    out = ds_root / "contact_sheet.png"
    cv2.imwrite(str(out), sheet)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", default="demo")
    ap.add_argument("--num-samples", type=int, default=24)
    ap.add_argument("--output-root", default=str(REPO / "outputs" / "datagen"))
    ap.add_argument("--config", default=str(REPO / "datagen" / "randomize.yaml"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--skip-render", action="store_true", help="reuse existing raw/ renders")
    args = ap.parse_args()

    ds_root = Path(args.output_root) / args.dataset_id
    ds_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_render:
        cmd = [_blender(), "--background", "--python", str(REPO / "datagen" / "render_samples.py"), "--",
               "--dataset-id", args.dataset_id, "--num-samples", str(args.num_samples),
               "--output-root", args.output_root, "--config", args.config]
        if args.seed is not None:
            cmd += ["--seed", str(args.seed)]
        print("[build] stage 1: Blender render")
        if subprocess.run(cmd).returncode != 0:
            raise SystemExit("stage 1 (render) failed")

    cmd = [sys.executable, str(REPO / "datagen" / "sensor_effects.py"),
           "--dataset-id", args.dataset_id, "--output-root", args.output_root, "--config", args.config]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    print("[build] stage 2: sensor effects")
    if subprocess.run(cmd).returncode != 0:
        raise SystemExit("stage 2 (sensor effects) failed")

    labels = [json.loads(l) for l in open(ds_root / "labels.jsonl")]
    sheet = _contact_sheet(ds_root)
    manifest = dict(
        dataset_id=args.dataset_id,
        num_samples=len(labels),
        layout=dict(images="images/<stem>.jpg", thermal="thermal/<stem>.png",
                    masks="masks/<stem>.png", labels="labels.jsonl"),
        label_schema=["intrinsics.K/width/height/focal", "geometry.distance/az/el/roll/phase",
                      "pose.R_target_in_cam/t_target_in_cam_m/target_quat_xyzw/camera_position_m",
                      "illumination.eclipse/sun_vec/phase_angle_deg",
                      "appearance.degradation/mli", "keypoints[].uv/in_frame/occluded/visible",
                      "segmentation.bbox_xyxy/area_px/component_px/fill_fraction",
                      "sensor.background/lens_distortion_k1/psf/motion_blur/jpeg/thermal_downscale"],
    )
    (ds_root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[build] done: {len(labels)} samples in {ds_root}")
    if sheet:
        print(f"[build] contact sheet -> {sheet}")


if __name__ == "__main__":
    main()
