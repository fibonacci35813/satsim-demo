"""
perception/pnp.py
=================
EPnP + RANSAC 6-DoF pose estimation.
Takes detected 2-D keypoints + 3-D landmark positions → rotation + translation.

Usage (standalone):
    python perception/pnp.py --labels outputs/frames/labels.json [--gt-compare]
"""

import os, sys, json, yaml, argparse
import numpy as np
import cv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from engine.camera import blender_cam_to_opencv, load_intrinsics
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root


def load_keypoints_3d(sat_cfg_path=None):
    """Load 3-D landmarks (physical metres) from config/satellite.yaml."""
    if sat_cfg_path is None:
        sat_cfg_path = os.path.join(REPO, "config", "satellite.yaml")
    with open(sat_cfg_path) as f:
        cfg = yaml.safe_load(f)
    sf = float(cfg["target_scale_factor"])
    pts3d = np.array([[p["xyz"][0], p["xyz"][1], p["xyz"][2]]
                      for p in cfg["keypoints"]], dtype=np.float64) * sf
    names = [p["name"] for p in cfg["keypoints"]]
    return pts3d, names


def solve_pnp(pts3d, pts2d, valid, K, dist_coeffs=None, min_pts=6):
    """
    EPnP + RANSAC pose estimation.

    Parameters
    ----------
    pts3d : (N, 3) float64 — 3-D landmark positions (metres)
    pts2d : (N, 2) float64 — detected 2-D keypoint positions (pixels)
    valid : (N,)   bool    — which keypoints were detected
    K     : (3, 3) float64 — camera intrinsics
    dist_coeffs : (4,) or None — lens distortion (None = zero)

    Returns
    -------
    dict with keys:
        success  bool
        rvec     (3,)  Rodrigues rotation vector
        tvec     (3,)  translation vector (metres, camera frame)
        R        (3,3) rotation matrix
        inliers  int   RANSAC inlier count
    """
    if dist_coeffs is None:
        dist_coeffs = np.zeros(4, dtype=np.float64)

    valid = np.asarray(valid, dtype=bool)
    obj_pts = pts3d[valid].reshape(-1, 1, 3).astype(np.float64)
    img_pts = pts2d[valid].reshape(-1, 1, 2).astype(np.float64)

    if len(obj_pts) < min_pts:
        return dict(success=False, rvec=None, tvec=None, R=None, inliers=0)

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj_pts, img_pts, K, dist_coeffs,
        flags=cv2.SOLVEPNP_EPNP,
        reprojectionError=3.0,
        iterationsCount=200,
        confidence=0.999,
    )
    if not ok or inliers is None or len(inliers) < 4:
        return dict(success=False, rvec=rvec, tvec=tvec, R=None, inliers=0)

    R, _ = cv2.Rodrigues(rvec)
    return dict(success=True, rvec=rvec.ravel(), tvec=tvec.ravel(),
                R=R, inliers=int(len(inliers)))


def rotation_error_deg(R_est, R_gt):
    """Geodesic rotation error in degrees."""
    dR  = R_est @ R_gt.T
    cos = np.clip((np.trace(dR) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(cos)))


def translation_error_m(t_est, t_gt):
    return float(np.linalg.norm(t_est - t_gt))


def gt_pose_from_label(label, pts3d_model, K):
    """
    Re-derive ground-truth (R, t) from the stored label.
    The target sits at the world origin; the camera is at rel_pos.
    R_cw = look-at rotation; t_cw = -R_cw @ cam_pos.
    """
    cam_pos = np.array(label["rel_pos_m"], dtype=np.float64)
    if label.get("camera_quat_xyzw") is not None:
        x, y, z, w = label["camera_quat_xyzw"]
        R_cv, t_cv = blender_cam_to_opencv(cam_pos, [w, x, y, z])
        from scipy.spatial.transform import Rotation
        tx, ty, tz, tw = label["target_quat_xyzw"]
        R_tgt = Rotation.from_quat([tx, ty, tz, tw]).as_matrix()
        return R_cv @ R_tgt, t_cv

    # look-at: camera -Z toward origin
    fwd = -cam_pos / (np.linalg.norm(cam_pos) + 1e-9)
    up  = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(fwd, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    up2   = np.cross(right, fwd)
    # Blender: -Z fwd → OpenCV: +Z fwd
    R_bl = np.stack([right, up2, fwd], axis=0)
    flip = np.diag([1.0, -1.0, -1.0])
    R_cv = flip @ R_bl
    t_cv = -R_cv @ cam_pos

    # apply target attitude (quat_xyzw)
    from scipy.spatial.transform import Rotation
    x, y, z, w = label["target_quat_xyzw"]
    R_tgt = Rotation.from_quat([x, y, z, w]).as_matrix()
    # world points: R_tgt @ p_model.  Camera observes: R_cv @ (R_tgt @ p) + t_cv
    R_gt = R_cv @ R_tgt
    return R_gt, t_cv


# ── main evaluation ───────────────────────────────────────────────────────────
def evaluate(labels_path=None, sat_cfg_path=None, kp_2d_source="gt",
             kp_net_ckpt=None, verbose=False):
    """
    Evaluate PnP pose error over a sequence.
    kp_2d_source: 'gt' uses ground-truth 2-D projections from labels.json
                  'net' uses the trained keypoint net (requires kp_net_ckpt)
    Returns list of per-frame result dicts.
    """
    if labels_path is None:
        labels_path = os.path.join(REPO, "outputs", "frames", "labels.json")
    with open(labels_path) as f:
        labels = json.load(f)

    pts3d, kp_names = load_keypoints_3d(sat_cfg_path)
    K, W, H = load_intrinsics()

    if kp_2d_source == "net":
        if kp_net_ckpt is None:
            kp_net_ckpt = os.path.join(REPO, "outputs", "kp_net.pt")
        from perception.keypoints import infer as kp_infer

    results = []
    rot_errs, tra_errs = [], []
    frame_dir = os.path.dirname(labels_path)

    for lb in labels:
        fidx = lb["frame"]
        pts2d_gt = np.array(lb["keypoints_2d"], dtype=np.float64)
        valid_gt = np.array(lb["keypoints_valid"], dtype=bool)

        if kp_2d_source == "net":
            img_path = os.path.join(frame_dir, f"frame_{fidx:04d}_fused.png")
            if not os.path.exists(img_path):
                img_path = img_path.replace("_fused.png", "_rgb.png")
            pts2d, confs = kp_infer(img_path, kp_net_ckpt)
            valid = confs >= 0
        else:
            pts2d, valid = pts2d_gt, valid_gt

        res = solve_pnp(pts3d, pts2d, valid, K)

        rot_err = tra_err = None
        if res["success"]:
            R_gt, t_gt = gt_pose_from_label(lb, pts3d, K)
            rot_err = rotation_error_deg(res["R"], R_gt)
            tra_err = translation_error_m(res["tvec"], t_gt)
            rot_errs.append(rot_err)
            tra_errs.append(tra_err)

        rec = dict(frame=fidx, eclipse=lb.get("eclipse", False),
                   range_m=lb.get("range_m"), **res,
                   rot_err_deg=rot_err, tra_err_m=tra_err)
        results.append(rec)

        if verbose and res["success"]:
            print(f"  f{fidx:04d}  range={lb.get('range_m',0):.1f}m  "
                  f"rot={rot_err:.2f}°  tra={tra_err:.3f}m  "
                  f"inliers={res['inliers']}")

    if rot_errs:
        print(f"\nPnP results over {len(rot_errs)}/{len(labels)} frames:")
        print(f"  rot error  : mean={np.mean(rot_errs):.2f}°  "
              f"median={np.median(rot_errs):.2f}°")
        print(f"  trans error: mean={np.mean(tra_errs):.3f}m  "
              f"median={np.median(tra_errs):.3f}m")
    else:
        print("No successful PnP solutions — check keypoint visibility.")

    return results


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels",  type=str, default=None)
    ap.add_argument("--source",  type=str, default="gt",
                    choices=["gt", "net"], help="keypoint source")
    ap.add_argument("--ckpt",    type=str, default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_root = resolve_run_root(args.run_id, args.output_root)
    ensure_run_tree(run_root)
    labels_path = args.labels or os.path.join(run_root, "relative", "frames", "labels.json")
    results = evaluate(labels_path=labels_path, kp_2d_source=args.source,
                       kp_net_ckpt=args.ckpt, verbose=args.verbose)
    out_path = args.out or os.path.join(run_root, "relative", "perception", "pnp_results.json")
    with open(out_path, "w") as f:
        json.dump(_jsonable(results), f, indent=2)
    print(f"PnP results saved -> {out_path}")
