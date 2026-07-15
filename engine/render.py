"""
engine/render.py
================
Per-frame render operations: set poses, render the three passes, project keypoints.
Called from engine/render_sequence.py (runs inside Blender).
"""

import bpy
import numpy as np
from mathutils import Vector, Quaternion
import os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


# ── pose helpers ──────────────────────────────────────────────────────────────
def set_target_attitude(objs, quat_xyzw):
    """Apply target attitude (scipy [x,y,z,w]) to all target mesh objects."""
    x, y, z, w = quat_xyzw
    bq = Quaternion((w, x, y, z))       # Blender uses (w,x,y,z)
    for o in objs:
        o.rotation_mode       = 'QUATERNION'
        o.rotation_quaternion = bq


def set_camera_lookat(cam_obj, pos_m):
    """Place camera at pos_m (metres) tracking toward the world origin."""
    cam_obj.location = Vector(pos_m)
    direction = -Vector(pos_m)           # toward origin
    rot = direction.to_track_quat('-Z', 'Y')
    cam_obj.rotation_mode       = 'QUATERNION'
    cam_obj.rotation_quaternion = rot


def set_sun(sun_obj, sun_dir_lvlh, is_eclipse):
    """Orient the sun lamp and set its energy (0 during eclipse)."""
    d   = Vector(sun_dir_lvlh)
    rot = d.to_track_quat('-Z', 'Y')
    sun_obj.rotation_mode       = 'QUATERNION'
    sun_obj.rotation_quaternion = rot
    sun_obj.data.energy = 0.0 if is_eclipse else 3.0


# ── render helpers ────────────────────────────────────────────────────────────
def _render(path, samples):
    bpy.context.scene.render.filepath = path
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    if bpy.context.scene.render.engine == "CYCLES":
        bpy.context.scene.cycles.samples = samples
    bpy.ops.render.render(write_still=True)


# ── keypoint projection ───────────────────────────────────────────────────────
def _camera_extrinsics(cam_obj):
    """Extract OpenCV (R, t) from Blender camera object."""
    loc = np.array(cam_obj.location)
    q   = cam_obj.rotation_quaternion          # Blender (w,x,y,z)
    w, x, y, z = q.w, q.x, q.y, q.z
    from scipy.spatial.transform import Rotation
    R_bl = Rotation.from_quat([x, y, z, w]).as_matrix()
    flip = np.diag([1.0, -1.0, -1.0])
    R_cv = flip @ R_bl
    t_cv = -R_cv @ loc
    return R_cv, t_cv


# ── main per-frame function ───────────────────────────────────────────────────
def render_frame(frame_idx, rel_pos, target_quat, sun_dir, is_eclipse,
                 objs, cam_obj, sun_obj,
                 vis_mats, seg_mats, therm_store,
                 scene_cfg, keypts_world,
                 K, W, H, out_dir,
                 swap_fn, update_therm_fn):
    """
    Render the three passes for one frame and project keypoints.
    Returns (uv Nx2, valid Nx bool).
    """
    from engine.scene import swap_materials, update_thermal
    from engine.camera import project_points

    prefix = os.path.join(out_dir, f"frame_{frame_idx:04d}")

    # ── pose ──
    set_target_attitude(objs, target_quat)
    set_camera_lookat(cam_obj, rel_pos)
    set_sun(sun_obj, sun_dir, is_eclipse)
    bpy.context.view_layer.update()

    # ── VIS ──
    swap_fn(objs, vis_mats)
    _render(prefix + "_rgb.png", scene_cfg.get("samples_vis", 32))

    # ── SEG (emission-only: disable world background strength temporarily) ──
    world_bg = bpy.context.scene.world.node_tree.nodes.get("Background")
    if world_bg:
        orig_strength = world_bg.inputs["Strength"].default_value
        world_bg.inputs["Strength"].default_value = 0.0
    swap_fn(objs, seg_mats)
    _render(prefix + "_seg.png", scene_cfg.get("samples_seg", 1))
    if world_bg:
        world_bg.inputs["Strength"].default_value = orig_strength

    # ── THERMAL ──
    update_therm_fn(objs, therm_store, sun_dir, is_eclipse)
    therm_mats = {n: e[0] for n, e in therm_store.items()}
    swap_fn(objs, therm_mats)
    _render(prefix + "_thermal.png", scene_cfg.get("samples_thermal", 1))

    # ── keypoints ──
    R_cv, t_cv = _camera_extrinsics(cam_obj)
    uv, valid  = project_points(keypts_world, R_cv, t_cv, K, W, H)
    return uv.tolist(), valid.tolist()
