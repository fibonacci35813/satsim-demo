"""
fusion/fuse_sequence.py
=======================
Batch-fuse every rendered frame pair (rgb + thermal) -> fused.
Run after render_sequence.py:
    python fusion/fuse_sequence.py
"""

import os, sys, glob
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fusion.tsifsd import fuse_rgb

FRAMES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "outputs", "frames")


def fuse_sequence(frames_dir=FRAMES, force=False):
    rgb_paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*_rgb.png")))
    if not rgb_paths:
        print(f"No RGB frames found in {frames_dir}. Run render_sequence.py first.")
        return

    print(f"Fusing {len(rgb_paths)} frames ...")
    for rgb_path in rgb_paths:
        stem      = os.path.basename(rgb_path).replace("_rgb.png", "")
        tir_path  = os.path.join(frames_dir, stem + "_thermal.png")
        fuse_path = os.path.join(frames_dir, stem + "_fused.png")

        if os.path.exists(fuse_path) and not force:
            continue
        if not os.path.exists(tir_path):
            print(f"  [skip] missing thermal for {stem}")
            continue

        vis = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
        tir = np.array(Image.open(tir_path).convert("RGB"), dtype=np.float32) / 255.0
        fused = fuse_rgb(vis, tir)
        Image.fromarray((fused * 255).astype(np.uint8)).save(fuse_path)

    print(f"Done — fused images in {frames_dir}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Re-fuse even if output exists")
    args = ap.parse_args()
    fuse_sequence(force=args.force)
