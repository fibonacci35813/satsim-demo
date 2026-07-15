"""
engine/scene.py
===============
Blender scene initialisation: import target, lights, materials (VIS / SEG / THERMAL).
All functions are called once from render_sequence.py at startup.
"""

import bpy
import numpy as np
from mathutils import Vector
import os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# ── component pass-index mapping (must match import_target.py) ───────────────
COMP_INDEX = {"body": 1, "panel": 2, "antenna": 3, "other": 4}

NAME_RULES = [
    (("panel", "solar", "array", "wing", "sa_"), "panel"),
    (("antenna", "dish", "feed", "horn", "hga", "lga", "boom", "altim",
      "doris", "jmr", "altimeter"), "antenna"),
    (("body", "bus", "core", "structure", "hull", "proteus", "platform",
      "main body", "foil"), "body"),
]

# ── material parameters per component ────────────────────────────────────────
VIS_PARAMS = {
    1: dict(color=(0.75, 0.75, 0.80, 1), metallic=0.85, roughness=0.25),  # body/MLI
    2: dict(color=(0.03, 0.04, 0.18, 1), metallic=0.00, roughness=0.30),  # solar panel
    3: dict(color=(0.80, 0.60, 0.08, 1), metallic=0.80, roughness=0.18),  # antenna/foil
    4: dict(color=(0.70, 0.70, 0.70, 1), metallic=0.20, roughness=0.50),  # other
}

SEG_COLORS = {
    1: (1.0, 0.2, 0.2, 1.0),   # body    → red
    2: (0.2, 0.2, 1.0, 1.0),   # panel   → blue
    3: (1.0, 0.8, 0.2, 1.0),   # antenna → gold
    4: (0.6, 0.6, 0.6, 1.0),   # other   → grey
}

THERMAL_PARAMS = {
    1: dict(T_base=280, T_sun=30),   # body (MLI insulated)
    2: dict(T_base=270, T_sun=20),   # panel (efficient)
    3: dict(T_base=285, T_sun=45),   # antenna (high absorptivity)
    4: dict(T_base=265, T_sun=25),   # other
}
T_ECLIPSE = 200.0
T_MIN, T_MAX = 175.0, 345.0


# ── helpers ───────────────────────────────────────────────────────────────────
def _temp_to_rgba(T):
    t = float(np.clip((T - T_MIN) / (T_MAX - T_MIN), 0, 1))
    r = np.clip(2 * t - 0.5, 0, 1)
    g = np.clip(1 - abs(2 * t - 1), 0, 1) * 0.8
    b = np.clip(1 - 2 * t, 0, 1)
    return (r, g, b, 1.0)


def _emission_mat(name, rgba, strength=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out  = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value    = rgba
    emit.inputs["Strength"].default_value = strength
    mat.node_tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat, emit


def _pbr_mat(name, color, metallic, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out  = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Metallic"].default_value   = metallic
    bsdf.inputs["Roughness"].default_value  = roughness
    mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _classify(name):
    low = name.lower()
    for keys, comp in NAME_RULES:
        if any(k in low for k in keys):
            return comp
    return "other"


# ── public API ────────────────────────────────────────────────────────────────
def reset_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    for col in (bpy.data.meshes, bpy.data.materials,
                bpy.data.lights, bpy.data.cameras):
        for b in list(col):
            col.remove(b)
    world = bpy.context.scene.world
    if not world:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    nodes.clear()
    bg  = nodes.new("ShaderNodeBackground")
    out = nodes.new("ShaderNodeOutputWorld")
    bg.inputs["Color"].default_value    = (0.0, 0.0, 0.0, 1.0)
    bg.inputs["Strength"].default_value = 0.0
    world.node_tree.links.new(bg.outputs["Background"], out.inputs["Surface"])


def import_and_scale_target(glb_path, scale_factor):
    """Import jason1.glb, classify parts, apply physical scale. Returns mesh objects."""
    if not os.path.exists(glb_path):
        raise FileNotFoundError(f"Model not found: {glb_path}")
    bpy.ops.import_scene.gltf(filepath=glb_path)

    objs = [o for o in bpy.data.objects if o.type == 'MESH']
    for o in objs:
        comp = _classify(o.name)
        # fall back to material names
        if comp == "other":
            for m in (o.data.materials or []):
                if m:
                    c2 = _classify(m.name)
                    if c2 != "other":
                        comp = c2
                        break
        o.pass_index  = COMP_INDEX[comp]
        o["component"] = COMP_INDEX[comp]
        o.scale = Vector((scale_factor,) * 3)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(scale=True)
    return objs


def setup_lights():
    """Add sun lamp + dim Earth-albedo fill. Returns sun object."""
    bpy.ops.object.light_add(type='SUN', location=(0, 0, 100))
    sun = bpy.context.active_object
    sun.name = "Sun"
    sun.data.energy = 3.0
    sun.data.angle  = np.radians(0.53)

    bpy.ops.object.light_add(type='AREA', location=(0, 60, -60))
    fill = bpy.context.active_object
    fill.name = "EarthAlbedo"
    fill.data.energy = 0.18
    fill.data.color  = (0.3, 0.5, 1.0)
    fill.data.size   = 120.0
    return sun


def add_camera(scene_cfg):
    """Add inspector camera, set intrinsics from scene_cfg dict. Returns cam object."""
    bpy.ops.object.camera_add(location=(0, -30, 0))
    cam_obj = bpy.context.active_object
    cam_obj.name = "InspectorCam"
    bpy.context.scene.camera = cam_obj

    W, H = scene_cfg["resolution"]
    cam = cam_obj.data
    cam.lens         = scene_cfg["focal_length_mm"]
    cam.sensor_width = scene_cfg["sensor_width_mm"]
    cam.sensor_fit   = 'HORIZONTAL'

    scene = bpy.context.scene
    scene.render.resolution_x          = W
    scene.render.resolution_y          = H
    scene.render.resolution_percentage = 100
    scene.render.engine                 = scene_cfg.get("render_engine", "CYCLES")
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = scene_cfg.get("samples_vis", 32)
        if scene_cfg.get("use_gpu", False):
            bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "CUDA"
            scene.cycles.device = "GPU"
    return cam_obj


def build_material_sets(objs):
    """
    Pre-build VIS, SEG and THERMAL materials for all target mesh objects.
    Returns:
        vis_mats     dict  obj.name -> bpy.Material  (PBR)
        seg_mats     dict  obj.name -> bpy.Material  (flat emission)
        therm_store  dict  obj.name -> (bpy.Material, emit_node)
    """
    vis_mats, seg_mats, therm_store = {}, {}, {}
    for o in objs:
        idx  = o.get("component", 4)
        slug = o.name[:24].replace(" ", "_")

        # VIS
        vp = VIS_PARAMS[idx]
        vis_mats[o.name] = _pbr_mat(f"vis_{slug}", vp["color"], vp["metallic"], vp["roughness"])

        # SEG
        sm, _ = _emission_mat(f"seg_{slug}", SEG_COLORS[idx], strength=1.0)
        seg_mats[o.name] = sm

        # THERMAL (emission colour updated per frame)
        init_T = THERMAL_PARAMS[idx]["T_base"]
        tm, emit = _emission_mat(f"therm_{slug}", _temp_to_rgba(init_T), strength=4.0)
        therm_store[o.name] = (tm, emit)

    return vis_mats, seg_mats, therm_store


def swap_materials(objs, mat_dict):
    """Replace each object's material slots with the corresponding material."""
    for o in objs:
        m = mat_dict.get(o.name)
        if m is None:
            continue
        o.data.materials.clear()
        o.data.materials.append(m)


def update_thermal(objs, therm_store, sun_dir, is_eclipse):
    """Recolour thermal emission materials based on solar exposure / eclipse state."""
    for o in objs:
        entry = therm_store.get(o.name)
        if entry is None:
            continue
        tm, emit = entry
        idx = o.get("component", 4)
        tp  = THERMAL_PARAMS[idx]

        if is_eclipse:
            T = T_ECLIPSE
        else:
            try:
                polys = o.data.polygons
                avg_n = np.mean([[*p.normal] for p in polys], axis=0)
                wn    = np.array(o.matrix_world.to_3x3() @ Vector(avg_n))
                wn   /= np.linalg.norm(wn) + 1e-9
                dot   = float(max(0.0, np.dot(wn, np.asarray(sun_dir))))
            except Exception:
                dot = 0.5
            T = tp["T_base"] + tp["T_sun"] * dot

        emit.inputs["Color"].default_value = _temp_to_rgba(T)
