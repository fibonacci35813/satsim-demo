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
def set_target_attitude(target_root, quat_xyzw):
    """Apply target attitude (scipy [x,y,z,w]) to TARGET_ROOT empty."""
    x, y, z, w = quat_xyzw
    bq = Quaternion((w, x, y, z))       # Blender uses (w,x,y,z)
    target_root.rotation_mode       = 'QUATERNION'
    target_root.rotation_quaternion = bq


def set_camera_lookat(cam_obj, pos_m):
    """Place camera at pos_m (metres) tracking toward the world origin."""
    cam_obj.location = Vector(pos_m)
    direction = -Vector(pos_m)           # toward origin
    rot = direction.to_track_quat('-Z', 'Y')
    cam_obj.rotation_mode       = 'QUATERNION'
    cam_obj.rotation_quaternion = rot


def set_camera_pose(cam_obj, pos_m, quat_xyzw=None):
    """Place camera at pos_m and optionally apply a Blender-compatible quaternion."""
    cam_obj.location = Vector(pos_m)
    if quat_xyzw is None:
        set_camera_lookat(cam_obj, pos_m)
        return
    x, y, z, w = quat_xyzw
    cam_obj.rotation_mode = 'QUATERNION'
    cam_obj.rotation_quaternion = Quaternion((w, x, y, z))


def set_sun(sun_obj, sun_dir_lvlh, is_eclipse):
    """Orient the sun lamp and set its energy (0 during eclipse)."""
    d   = Vector(sun_dir_lvlh)
    rot = d.to_track_quat('-Z', 'Y')
    sun_obj.rotation_mode       = 'QUATERNION'
    sun_obj.rotation_quaternion = rot
    sun_obj.data.energy = 0.0 if is_eclipse else 3.0


# ── render helpers ────────────────────────────────────────────────────────────
def _render(path, samples):
    scene = bpy.context.scene
    scene.render.filepath = path
    scene.render.image_settings.file_format = 'PNG'
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = samples
    else:  # BLENDER_EEVEE or BLENDER_EEVEE_NEXT
        try:
            scene.eevee.taa_render_samples = samples
        except AttributeError:
            pass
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
    # R_bl maps LOCAL→WORLD (active rotation); world→camera needs transpose
    R_cv = flip @ R_bl.T
    t_cv = -R_cv @ loc
    return R_cv, t_cv


# ── main per-frame function ───────────────────────────────────────────────────
def render_frame(frame_idx, rel_pos, target_quat, sun_dir, is_eclipse,
                 objs, target_root, cam_obj, sun_obj,
                 orig_mats, seg_slot_mats, therm_slot_store, slot_comps_map,
                 scene_cfg, kps_bu, scale_factor,
                 K, W, H, out_dir, camera_quat_xyzw=None):
    """
    Render the three passes for one frame and project keypoints.
    Returns (uv Nx2 list, valid Nx bool list).
    """
    from engine.scene import (swap_material_slots, restore_orig_mats,
                               update_thermal)
    from engine.camera import project_points
    from scipy.spatial.transform import Rotation

    prefix = os.path.join(out_dir, f"frame_{frame_idx:04d}")

    # ── pose ──
    set_target_attitude(target_root, target_quat)
    set_camera_pose(cam_obj, rel_pos, quat_xyzw=camera_quat_xyzw)
    set_sun(sun_obj, sun_dir, is_eclipse)
    bpy.context.view_layer.update()

    # ── VIS: restore model's original materials ──
    restore_orig_mats(objs, orig_mats)
    vis_samples = scene_cfg.get("eevee_samples_vis", scene_cfg.get("samples_vis", 32))
    _render(prefix + "_rgb.png", vis_samples)

    # ── SEG (emission-only; world background already 0) ──
    world_bg = bpy.context.scene.world.node_tree.nodes.get("Background")
    if world_bg:
        orig_strength = world_bg.inputs["Strength"].default_value
        world_bg.inputs["Strength"].default_value = 0.0
    for o in objs:
        mats = seg_slot_mats.get(o.name, [])
        if mats:
            swap_material_slots(o, mats)
    flat_samples = scene_cfg.get("eevee_samples_flat", scene_cfg.get("samples_seg", 1))
    _render(prefix + "_seg.png", flat_samples)
    if world_bg:
        world_bg.inputs["Strength"].default_value = orig_strength

    # ── THERMAL ──
    update_thermal(objs, slot_comps_map, therm_slot_store, sun_dir, is_eclipse)
    for o in objs:
        therm_mats = [pair[0] for pair in therm_slot_store.get(o.name, [])]
        if therm_mats:
            swap_material_slots(o, therm_mats)
    _render(prefix + "_thermal.png", flat_samples)

    # ── keypoints: rotate by target attitude ──
    R_target = Rotation.from_quat(target_quat).as_matrix()   # [x,y,z,w]
    kp_local = np.asarray(kps_bu, dtype=np.float64) * scale_factor
    keypts_world = (R_target @ kp_local.T).T

    R_cv, t_cv = _camera_extrinsics(cam_obj)
    uv, valid  = project_points(keypts_world, R_cv, t_cv, K, W, H)
    return uv.tolist(), valid.tolist()
