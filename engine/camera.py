"""
engine/camera.py
================
Camera intrinsics + 3-D→2-D projection utility.
Pure Python — no Blender dependency.  Importable by perception/ and validate/.
"""

import numpy as np
import yaml
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


_CAMERAS_CFG = os.path.join(REPO, "config", "cameras.yaml")


def load_camera_profile(name, cameras_cfg=None):
    """
    Load a named camera profile from config/cameras.yaml.
    Returns (K 3×3, W, H, scene_cfg_overrides dict).
    scene_cfg_overrides contains focal_length_mm, sensor_width_mm, resolution
    so the caller can patch scene_cfg before passing it to add_camera().
    """
    if cameras_cfg is None:
        cameras_cfg = _CAMERAS_CFG
    with open(cameras_cfg) as f:
        profiles = yaml.safe_load(f)
    if name not in profiles:
        available = ", ".join(profiles.keys())
        raise ValueError(f"Unknown camera '{name}'. Available: {available}")
    p = profiles[name]
    W, H = p["resolution"]
    sw = p["sensor_width_mm"]
    fov_rad = np.radians(p["fov_deg"])
    fx = fy = (W / 2) / np.tan(fov_rad / 2)
    fl_mm = fx * sw / W
    K = np.array([[fx,  0, W / 2.0],
                  [ 0, fy, H / 2.0],
                  [ 0,  0,     1.0]], dtype=np.float64)
    overrides = dict(
        focal_length_mm = fl_mm,
        sensor_width_mm = sw,
        resolution      = [int(W), int(H)],
    )
    return K, int(W), int(H), overrides


def list_camera_profiles(cameras_cfg=None):
    """Return {name: description} for all profiles in cameras.yaml."""
    if cameras_cfg is None:
        cameras_cfg = _CAMERAS_CFG
    with open(cameras_cfg) as f:
        profiles = yaml.safe_load(f)
    return {k: v.get("description", "") for k, v in profiles.items()}


def load_intrinsics(cfg_path=None):
    """Return (K 3×3, W, H) from config/scene.yaml."""
    if cfg_path is None:
        cfg_path = os.path.join(REPO, "config", "scene.yaml")
    with open(cfg_path) as f:
        c = yaml.safe_load(f)
    W, H = c["resolution"]
    fl, sw = c["focal_length_mm"], c["sensor_width_mm"]
    fx = fy = fl / sw * W       # square pixels
    K = np.array([[fx,  0, W / 2.0],
                  [ 0, fy, H / 2.0],
                  [ 0,  0,     1.0]], dtype=np.float64)
    return K, int(W), int(H)


def project_points(pts3d, R, t, K, W, H):
    """
    Project Nx3 world-frame points through pose (R, t) and intrinsics K.
    OpenCV convention: P_cam = R @ P_world + t;  u=fx*X/Z+cx.
    Returns:
        uv    (N, 2)  pixel coordinates (may be outside frame)
        valid (N,)    bool — in front of camera AND inside [0,W)×[0,H)
    """
    pts3d = np.asarray(pts3d, dtype=np.float64)
    p_cam = (R @ pts3d.T).T + t            # Nx3
    in_front = p_cam[:, 2] > 0.01
    uv = np.full((len(pts3d), 2), -1.0)
    uv[in_front, 0] = K[0, 0] * p_cam[in_front, 0] / p_cam[in_front, 2] + K[0, 2]
    uv[in_front, 1] = K[1, 1] * p_cam[in_front, 1] / p_cam[in_front, 2] + K[1, 2]
    valid = (in_front
             & (uv[:, 0] >= 0) & (uv[:, 0] < W)
             & (uv[:, 1] >= 0) & (uv[:, 1] < H))
    return uv, valid


def blender_cam_to_opencv(cam_loc, cam_quat_wxyz):
    """
    Convert Blender camera location (3,) and quaternion (w,x,y,z) to
    OpenCV extrinsics (R 3×3, t 3,) such that P_cam = R @ P_world + t.

    Blender camera space: +X right, +Y up,  -Z forward
    OpenCV  camera space: +X right, +Y down, +Z forward
    Conversion: flip Y and Z  →  diag(1,-1,-1)
    """
    from scipy.spatial.transform import Rotation
    w, x, y, z = cam_quat_wxyz
    R_bl = Rotation.from_quat([x, y, z, w]).as_matrix()
    flip = np.diag([1.0, -1.0, -1.0])
    # R_bl maps LOCAL→WORLD; world→camera needs transpose
    R_cv = flip @ R_bl.T
    t_cv = -R_cv @ np.asarray(cam_loc, dtype=np.float64)
    return R_cv, t_cv
