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

# ── component pass-index mapping ──────────────────────────────────────────────
COMP_INDEX = {"body": 1, "panel": 2, "antenna": 3, "other": 4}

# Material-name classification rules (first match wins).
# Uses substring matching on lowercased material name.
MATERIAL_RULES = [
    (["solar panel", "solar panels"], "panel"),
    (["dish", "jmr", "doris", "trsr", "lra", "radiometer", "altim", "instrument"], "antenna"),
    (["main body", "foil", "engine base", "satellite_base", "satellite base", "square panel"], "body"),
    (["thruster", "steel panel", "bracket", "strut", "rim", "black surfaces", "grey", "white"], "other"),
]


def classify_material(mat_name):
    """Map a material name to a component label. First match wins."""
    low = mat_name.lower()
    for keywords, comp in MATERIAL_RULES:
        if any(k in low for k in keywords):
            return comp
    return "other"


# ── material parameters per component ────────────────────────────────────────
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
    """
    Import jason1.glb.  Returns (objs, target_root, orig_mats, slot_comps_map).

    - target_root   empty at world origin; all meshes parented to it; scale applied here.
    - orig_mats     dict obj.name -> [bpy.Material per slot]  (VIS pass restores these)
    - slot_comps_map dict obj.name -> [COMP_INDEX int per slot]
    """
    if not os.path.exists(glb_path):
        raise FileNotFoundError(f"Model not found: {glb_path}")
    bpy.ops.import_scene.gltf(filepath=glb_path)

    objs = [o for o in bpy.data.objects if o.type == 'MESH']

    # Save original materials and compute per-slot component ids
    orig_mats    = {}
    slot_comps_map = {}
    for o in objs:
        orig_mats[o.name] = [slot.material for slot in o.material_slots]
        comps = []
        for slot in o.material_slots:
            mat_name = slot.material.name if slot.material else ""
            comps.append(COMP_INDEX[classify_material(mat_name)])
        slot_comps_map[o.name] = comps
        # store as custom property for update_thermal (accessible without passing map)
        o["slot_comps"] = comps

    # Create TARGET_ROOT empty; parent all meshes; apply scale once at root
    bpy.ops.object.empty_add(type='PLAIN_AXES', location=(0, 0, 0))
    target_root = bpy.context.active_object
    target_root.name = "TARGET_ROOT"
    target_root.scale = Vector((scale_factor,) * 3)

    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = target_root
    bpy.ops.object.parent_set(type='OBJECT', keep_transform=True)

    bpy.ops.object.select_all(action='DESELECT')
    target_root.select_set(True)
    bpy.context.view_layer.objects.active = target_root
    bpy.ops.object.transform_apply(scale=True)

    return objs, target_root, orig_mats, slot_comps_map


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

    engine = scene_cfg.get("render_engine", "BLENDER_EEVEE_NEXT")
    scene.render.engine = engine

    if engine == "CYCLES":
        scene.cycles.samples = scene_cfg.get("samples_vis", 32)
        if scene_cfg.get("use_gpu", False):
            bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "CUDA"
            scene.cycles.device = "GPU"
    else:  # BLENDER_EEVEE or BLENDER_EEVEE_NEXT
        try:
            scene.eevee.taa_render_samples = scene_cfg.get("eevee_samples_vis", 16)
        except AttributeError:
            pass
        try:
            scene.eevee.use_bloom = False
        except AttributeError:
            pass

    return cam_obj


def build_material_sets(objs, slot_comps_map):
    """
    Pre-build per-slot SEG and THERMAL materials for all target mesh objects.
    Returns:
        seg_slot_mats   dict  obj.name -> [bpy.Material per slot]
        therm_slot_store dict obj.name -> [(bpy.Material, emit_node) per slot]
    """
    seg_slot_mats   = {}
    therm_slot_store = {}

    for o in objs:
        comps = slot_comps_map.get(o.name, [])
        slug  = o.name[:20].replace(" ", "_").replace("[", "").replace("]", "")

        seg_list   = []
        therm_list = []
        for si, comp in enumerate(comps):
            sm, _ = _emission_mat(f"seg_{slug}_{si}", SEG_COLORS[comp], strength=1.0)
            seg_list.append(sm)

            init_T = THERMAL_PARAMS[comp]["T_base"]
            tm, emit = _emission_mat(f"therm_{slug}_{si}", _temp_to_rgba(init_T), strength=4.0)
            therm_list.append((tm, emit))

        seg_slot_mats[o.name]   = seg_list
        therm_slot_store[o.name] = therm_list

    return seg_slot_mats, therm_slot_store


def swap_material_slots(obj, mat_list):
    """Replace obj's material slots with mat_list (order must match original slot count)."""
    obj.data.materials.clear()
    for m in mat_list:
        obj.data.materials.append(m)


def restore_orig_mats(objs, orig_mats):
    """Restore each object's original imported materials (for VIS pass)."""
    for o in objs:
        mats = orig_mats.get(o.name)
        if mats is not None:
            swap_material_slots(o, mats)


def update_thermal(objs, slot_comps_map, therm_slot_store, sun_dir, is_eclipse):
    """Recolour per-slot thermal emission materials based on solar exposure / eclipse."""
    sun_arr = np.asarray(sun_dir, dtype=np.float64)
    for o in objs:
        comps = slot_comps_map.get(o.name, [])
        slots = therm_slot_store.get(o.name, [])

        # Compute object-level sun exposure once (averaged polygon normals)
        if is_eclipse:
            dot = 0.0
        else:
            try:
                polys = o.data.polygons
                avg_n = np.mean([[*p.normal] for p in polys], axis=0)
                wn    = np.array(o.matrix_world.to_3x3() @ Vector(avg_n))
                wn   /= np.linalg.norm(wn) + 1e-9
                dot   = float(max(0.0, np.dot(wn, sun_arr)))
            except Exception:
                dot = 0.5

        for si, (tm, emit) in enumerate(slots):
            comp = comps[si] if si < len(comps) else 4
            tp   = THERMAL_PARAMS[comp]
            T    = T_ECLIPSE if is_eclipse else tp["T_base"] + tp["T_sun"] * dot
            emit.inputs["Color"].default_value = _temp_to_rgba(T)
