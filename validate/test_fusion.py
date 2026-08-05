"""
validate/test_fusion.py
=======================
Test TSIFSD fusion on a single VIS+THERMAL pair and write a comparison strip.
No Blender needed — runs on synthetic test images if rendered frames don't exist yet.

    python validate/test_fusion.py                 # uses rendered frames if available
    python validate/test_fusion.py --synthetic      # always uses synthetic test images
"""

import os, sys, argparse
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fusion.tsifsd import fuse_rgb
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root

REPO   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = os.path.join(REPO, "outputs", "frames")
OUT    = os.path.join(REPO, "outputs")


# ── synthetic test images ─────────────────────────────────────────────────────
def _make_synthetic(H=720, W=1280, eclipse=False):
    """Create a fake satellite silhouette in VIS and thermal bands."""
    vis = np.zeros((H, W, 3), dtype=np.float32)
    tir = np.zeros((H, W, 3), dtype=np.float32)

    cx, cy = W // 2, H // 2

    # body
    for y in range(cy - 60, cy + 60):
        for x in range(cx - 80, cx + 80):
            vis[y, x] = (0.75, 0.75, 0.80)
            tir[y, x] = (0.9, 0.5, 0.1) if not eclipse else (0.1, 0.1, 0.6)

    # solar panels
    for y in range(cy - 20, cy + 20):
        for x in range(cx - 260, cx - 90):
            vis[y, x] = (0.03, 0.04, 0.18) if not eclipse else (0.0, 0.0, 0.05)
            tir[y, x] = (0.6, 0.3, 0.05) if not eclipse else (0.05, 0.05, 0.5)
        for x in range(cx + 90, cx + 260):
            vis[y, x] = (0.03, 0.04, 0.18) if not eclipse else (0.0, 0.0, 0.05)
            tir[y, x] = (0.6, 0.3, 0.05) if not eclipse else (0.05, 0.05, 0.5)

    # add noise to VIS (simulates camera noise)
    vis += np.random.normal(0, 0.02, vis.shape).astype(np.float32)
    vis  = np.clip(vis, 0, 1)
    return vis, tir


def _run_test(vis, tir, label, out_path):
    fused = fuse_rgb(vis, tir)

    H, W = vis.shape[:2]
    strip = np.zeros((H, W * 3, 3), dtype=np.float32)
    strip[:, :W]      = vis
    strip[:, W:2*W]   = tir
    strip[:, 2*W:3*W] = np.stack([fused[:,:,0]]*3, axis=-1) \
        if fused.ndim == 2 else fused

    # text labels (drawn by PIL)
    img_pil = Image.fromarray((strip * 255).astype(np.uint8))
    try:
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(img_pil)
        font = ImageFont.load_default()
        for i, txt in enumerate(["VIS", "THERMAL", "FUSED"]):
            draw.text((i * W + 10, 10), txt, fill=(255, 220, 60), font=font)
        draw.text((10, 30), label, fill=(200, 200, 200), font=font)
    except Exception:
        pass
    img_pil.save(out_path)
    print(f"  Saved: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--frames", default=None)
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()

    run_root = resolve_run_root(args.run_id, args.output_root)
    ensure_run_tree(run_root)
    frames_dir = args.frames or os.path.join(run_root, "relative", "frames")
    out_root = args.out_root or os.path.join(run_root, "relative", "perception")
    os.makedirs(out_root, exist_ok=True)

    tests = []

    # Look for a rendered sunlit and an eclipse frame
    if not args.synthetic and os.path.isdir(frames_dir):
        import glob
        rgbs = sorted(glob.glob(os.path.join(frames_dir, "frame_*_rgb.png")))
        if rgbs:
            # first frame (sunlit), frame ~130 (eclipse)
            candidates = [rgbs[0]]
            if len(rgbs) > 130:
                candidates.append(rgbs[130])
            for p in candidates:
                stem = os.path.basename(p).replace("_rgb.png", "")
                tp   = os.path.join(FRAMES, stem + "_thermal.png")
                if os.path.exists(tp):
                    vis = np.array(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
                    tir = np.array(Image.open(tp).convert("RGB"), dtype=np.float32) / 255.0
                    tests.append((vis, tir, stem))

    if not tests:
        print("Using synthetic test images (no rendered frames found).")
        vis_sun,  tir_sun  = _make_synthetic(eclipse=False)
        vis_ecl,  tir_ecl  = _make_synthetic(eclipse=True)
        tests = [(vis_sun, tir_sun, "synthetic_sunlit"),
                 (vis_ecl, tir_ecl, "synthetic_eclipse")]

    print(f"\nRunning fusion tests ({len(tests)} cases):")
    for vis, tir, label in tests:
        out = os.path.join(out_root, f"fusion_test_{label}.png")
        _run_test(vis, tir, label, out)

    print("\n[HUMAN GATE]  Open the fusion_test_*.png images.")
    print("  • Sunlit frame : fused should show sharp detail from both bands.")
    print("  • Eclipse frame: VIS is near-black; TIR + fused should still show the target.")
    print("  If eclipse fused is also black, check that the THERMAL pass is generating")
    print("  non-zero emission for eclipse temperatures (~200 K -> blue but not black).")


if __name__ == "__main__":
    main()
