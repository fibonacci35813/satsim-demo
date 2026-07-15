"""
orchestrator/run_all.py
=======================
End-to-end runner.  Executes each stage in order, skipping stages whose
outputs already exist (idempotent).  Use --force to re-run all stages.

    python orchestrator/run_all.py
    python orchestrator/run_all.py --force
    python orchestrator/run_all.py --skip-render   # assumes frames exist
"""

import os, sys, subprocess, argparse, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NPZ      = os.path.join(REPO, "outputs", "trajectory", "scenario.npz")
LABELS   = os.path.join(REPO, "outputs", "frames",    "labels.json")
FUSED_0  = os.path.join(REPO, "outputs", "frames",    "frame_0000_fused.png")
VIDEO    = os.path.join(REPO, "outputs", "demo",       "inspection.mp4")
SEG_CKPT = os.path.join(REPO, "outputs", "seg_unet.pt")
KP_CKPT  = os.path.join(REPO, "outputs", "kp_net.pt")


def _sh(cmd, **kw):
    print(f"\n{'─'*60}\n$ {' '.join(cmd) if isinstance(cmd, list) else cmd}\n{'─'*60}")
    t0 = time.time()
    r  = subprocess.run(cmd, shell=isinstance(cmd, str), **kw)
    print(f"[{time.time()-t0:.1f}s  exit={r.returncode}]")
    if r.returncode != 0:
        print(f"STAGE FAILED (exit {r.returncode}).  Stopping.")
        sys.exit(r.returncode)
    return r


def _blender(script):
    blender = os.environ.get("BLENDER", "blender")
    return [blender, "--background", "--python", script, "--"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force",       action="store_true", help="Re-run all stages")
    ap.add_argument("--skip-render", action="store_true", help="Skip Blender render stage")
    ap.add_argument("--frames",      type=int, default=None,
                    help="Limit render to N frames (quick test)")
    ap.add_argument("--seg-epochs",  type=int, default=20)
    ap.add_argument("--kp-epochs",   type=int, default=30)
    args = ap.parse_args()

    os.chdir(REPO)

    # ── Stage 1: trajectory ────────────────────────────────────────────────────
    if args.force or not os.path.exists(NPZ):
        _sh([sys.executable, "dynamics/trajectory.py"])
    else:
        print(f"[skip] trajectory  ({NPZ} exists)")

    # ── Stage 2: render sequence ───────────────────────────────────────────────
    if args.skip_render:
        print("[skip] render (--skip-render)")
    elif args.force or not os.path.exists(LABELS):
        cmd = _blender("engine/render_sequence.py")
        if args.frames:
            cmd += ["--frames", str(args.frames)]
        _sh(cmd)
    else:
        print(f"[skip] render  ({LABELS} exists)")

    # ── Stage 3: fusion ────────────────────────────────────────────────────────
    if args.force or not os.path.exists(FUSED_0):
        _sh([sys.executable, "fusion/fuse_sequence.py"])
    else:
        print(f"[skip] fusion  ({FUSED_0} exists)")

    # ── Stage 4a: segmentation training ───────────────────────────────────────
    if args.force or not os.path.exists(SEG_CKPT):
        _sh([sys.executable, "perception/segmentation.py",
             "--train", f"--epochs={args.seg_epochs}"])
    else:
        print(f"[skip] seg training  ({SEG_CKPT} exists)")

    # ── Stage 4b: keypoint training ───────────────────────────────────────────
    if args.force or not os.path.exists(KP_CKPT):
        _sh([sys.executable, "perception/keypoints.py",
             "--train", f"--epochs={args.kp_epochs}"])
    else:
        print(f"[skip] kp training  ({KP_CKPT} exists)")

    # ── Stage 4c: PnP evaluation (ground-truth keypoints) ─────────────────────
    if os.path.exists(LABELS):
        _sh([sys.executable, "perception/pnp.py",
             "--labels", LABELS, "--source", "gt", "--verbose"])
    else:
        print("[skip] PnP eval — labels.json not found")

    # ── Stage 5: demo video ────────────────────────────────────────────────────
    if args.force or not os.path.exists(VIDEO):
        _sh([sys.executable, "demo/make_playback.py"])
    else:
        print(f"[skip] demo  ({VIDEO} exists)")

    print(f"\n{'='*60}")
    print("All stages complete.")
    print(f"  Trajectory : {NPZ}")
    print(f"  Frames     : {os.path.dirname(LABELS)}/")
    print(f"  Video      : {VIDEO}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
