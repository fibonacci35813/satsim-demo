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
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root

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
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--frames-dir", default=None)
    args = ap.parse_args()
    run_root = resolve_run_root(args.run_id, args.output_root)
    ensure_run_tree(run_root)
    frames_dir = args.frames_dir or os.path.join(run_root, "relative", "frames")
    fuse_sequence(frames_dir=frames_dir, force=args.force)
