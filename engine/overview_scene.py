"""
Blender scene helpers for the Earth-centred orbital overview.

All trajectory inputs are kilometres. The scene converts them with the explicit
visual convention configured in config/overview.yaml:
    Blender unit = km_per_blender_unit kilometres.
"""

import math
import os
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from engine.scene import reset_scene


def km_to_bu(value, cfg):
    return np.asarray(value, dtype=np.float64) / float(cfg["scale"]["km_per_blender_unit"])


def _mat_principled(name, color, metallic=0.0, roughness=0.45, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = alpha
    mat.diffuse_color = color
    if alpha < 1.0:
        mat.blend_method = "BLEND"
        mat.use_screen_refraction = True
        mat.show_transparent_back = True
    return mat


def _mat_emission(name, color, strength=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = color
    emit.inputs["Strength"].default_value = strength
    mat.node_tree.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    mat.diffuse_color = color
    return mat


def _resolve_repo_path(path_value):
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return path


def setup_render(cfg, resolution=None, preview=False):
    render_cfg = cfg["preview"] if preview else cfg["render"]
    if resolution is None:
        resolution = render_cfg["resolution"]
    scene = bpy.context.scene
    scene.render.resolution_x = int(resolution[0])
    scene.render.resolution_y = int(resolution[1])
    scene.render.resolution_percentage = 100
    scene.render.fps = int(render_cfg.get("fps", cfg["render"].get("fps", 24)))
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = bool(cfg["render"].get("transparent", False))

    engine = cfg["render"].get("engine", "BLENDER_EEVEE")
    scene.render.engine = engine
    samples = int(render_cfg.get("samples", cfg["render"].get("samples", 16)))
    if engine == "CYCLES":
        scene.cycles.samples = samples
    else:
        try:
            scene.eevee.taa_render_samples = samples
        except AttributeError:
            pass
    return resolution


def create_earth(cfg):
    radius = float(cfg["earth"]["radius_km"]) / float(cfg["scale"]["km_per_blender_unit"])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=radius, location=(0, 0, 0))
    earth = bpy.context.active_object
    earth.name = "Earth"
    bpy.ops.object.shade_smooth()

    texture_path = _resolve_repo_path(cfg["earth"].get("texture_path"))
    if texture_path and not texture_path.exists():
        raise FileNotFoundError(f"Configured Earth texture is missing: {texture_path}")

    if texture_path:
        mat = bpy.data.materials.new("Earth_texture")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(texture_path))
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.62
    else:
        mat = _mat_principled("Earth_procedural_placeholder", (0.05, 0.20, 0.42, 1.0), 0.0, 0.72)
        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 18.0
        noise.inputs["Detail"].default_value = 9.0
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.30
        ramp.color_ramp.elements[0].color = (0.02, 0.10, 0.32, 1.0)
        ramp.color_ramp.elements[1].position = 0.72
        ramp.color_ramp.elements[1].color = (0.10, 0.38, 0.18, 1.0)
        mat.node_tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        mat.node_tree.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        print("[overview] Earth texture not configured; using procedural placeholder material")
    earth.data.materials.append(mat)

    cloud_opacity = float(cfg["earth"].get("cloud_opacity", 0.0))
    if cloud_opacity > 0.0:
        cloud_radius = radius * float(cfg["earth"].get("cloud_radius_scale", 1.006))
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=96, ring_count=48, radius=cloud_radius, location=(0, 0, 0)
        )
        clouds = bpy.context.active_object
        clouds.name = "Earth_clouds"
        bpy.ops.object.shade_smooth()
        clouds.data.materials.append(_cloud_material(cfg, cloud_opacity))

    atmosphere_radius = radius * float(cfg["earth"].get("atmosphere_radius_scale", 1.035))
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=96, ring_count=32, radius=atmosphere_radius, location=(0, 0, 0)
    )
    atmosphere = bpy.context.active_object
    atmosphere.name = "Atmosphere"
    bpy.ops.object.shade_smooth()
    atmosphere.data.materials.append(
        _mat_principled("Atmosphere_blue_shell", (0.22, 0.52, 1.0, 0.16), 0.0, 0.2, alpha=0.16)
    )
    return earth, atmosphere


def _cloud_material(cfg, opacity):
    mat = bpy.data.materials.new("Earth_procedural_clouds")
    mat.use_nodes = True
    mat.blend_method = "BLEND"
    mat.show_transparent_back = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    cloud = nodes.new("ShaderNodeBsdfPrincipled")
    cloud.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, float(opacity))
    cloud.inputs["Roughness"].default_value = 0.8
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = float(cfg["earth"].get("cloud_noise_scale", 8.0))
    noise.inputs["Detail"].default_value = float(cfg["earth"].get("cloud_noise_detail", 8.0))
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.48
    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (float(opacity), float(opacity), float(opacity), 1.0)
    mix = nodes.new("ShaderNodeMixShader")
    mat.node_tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    mat.node_tree.links.new(ramp.outputs["Color"], mix.inputs["Fac"])
    mat.node_tree.links.new(transparent.outputs["BSDF"], mix.inputs[1])
    mat.node_tree.links.new(cloud.outputs["BSDF"], mix.inputs[2])
    mat.node_tree.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    mat.diffuse_color = (1.0, 1.0, 1.0, float(opacity))
    return mat


def create_space(cfg):
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    bg = nodes.get("Background")
    if bg:
        # World background IS the deep-space backdrop, so it stays near-black; a
        # tiny lift only avoids a totally dead black. Earth's dark side is lifted
        # by a dedicated fill LIGHT below (which does not touch the background),
        # not by cranking this -- otherwise "space" itself turns grey.
        bg.inputs["Color"].default_value = cfg["space"].get("ambient_color_rgba", [0.01, 0.015, 0.025, 1.0])
        bg.inputs["Strength"].default_value = float(cfg["space"].get("ambient_strength", 0.5))

    sun_dir = Vector(cfg["space"]["sun_direction_eci"]).normalized()
    bpy.ops.object.light_add(type="SUN", location=tuple(sun_dir * 20.0))
    sun_lamp = bpy.context.active_object
    sun_lamp.name = "Directional_Sun"
    sun_lamp.rotation_euler = sun_dir.to_track_quat("-Z", "Y").to_euler()
    sun_lamp.data.energy = float(cfg["space"].get("sun_energy", 4.0))
    sun_lamp.data.angle = math.radians(0.53)

    # Earthshine / scattering fill: a dim sun from roughly the opposite side that
    # lifts Earth's night side and the grazing-light cruise segments into a
    # readable dim blue, while leaving the star background untouched (lights only
    # illuminate geometry, not the world backdrop -- so space stays black).
    fill_energy = float(cfg["space"].get("fill_energy", 0.0))
    if fill_energy > 0.0:
        fill_dir = -sun_dir + Vector((0.0, 0.0, 0.25))
        bpy.ops.object.light_add(type="SUN", location=(0, 0, 0))
        fill = bpy.context.active_object
        fill.name = "Earthshine_Fill"
        fill.rotation_euler = fill_dir.normalized().to_track_quat("-Z", "Y").to_euler()
        fill.data.energy = fill_energy
        fill.data.color = tuple(cfg["space"].get("fill_color_rgb", [0.45, 0.6, 1.0]))
        fill.data.angle = math.radians(20.0)

    sun_distance = float(cfg["space"].get("visible_sun_distance_bu", 48.0))
    sun_radius = float(cfg["space"].get("visible_sun_radius_bu", 0.55))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=sun_radius, location=tuple(sun_dir * sun_distance))
    visible_sun = bpy.context.active_object
    visible_sun.name = "Visible_Sun"
    bpy.ops.object.shade_smooth()
    visible_sun.data.materials.append(_mat_emission("Visible_Sun_emission", (1.0, 0.86, 0.42, 1.0), 7.0))
    return sun_lamp, visible_sun


def create_star_field(cfg):
    count = int(cfg["space"].get("star_count", 300))
    shell = float(cfg["space"].get("star_shell_radius_bu", 90.0))
    radius = float(cfg["space"].get("star_radius_bu", 0.01))
    rng = np.random.default_rng(int(cfg["space"].get("star_seed", 7)))
    mats = [
        _mat_emission("Star_emission_cool", (0.75, 0.84, 1.0, 1.0), 1.7),
        _mat_emission("Star_emission_white", (0.92, 0.95, 1.0, 1.0), 2.1),
        _mat_emission("Star_emission_warm", (1.0, 0.86, 0.66, 1.0), 1.5),
    ]
    for i in range(count):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        loc = v * shell
        r = radius * rng.uniform(0.45, 1.75)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=r, location=tuple(loc))
        star = bpy.context.active_object
        star.name = f"star_{i:03d}"
        star.data.materials.append(mats[int(rng.integers(0, len(mats)))])

    band_count = int(cfg["space"].get("milky_way_star_count", 0))
    band_mat = _mat_emission("Star_emission_faint_band", (0.55, 0.62, 0.78, 1.0), 0.75)
    for i in range(band_count):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        z = rng.normal(0.0, 0.10)
        r_xy = math.sqrt(max(0.0, 1.0 - z * z))
        v = np.array([math.cos(theta) * r_xy, math.sin(theta) * r_xy, z], dtype=np.float64)
        v /= np.linalg.norm(v)
        loc = v * shell * rng.uniform(0.96, 1.02)
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=1,
            radius=radius * rng.uniform(0.35, 0.95),
            location=tuple(loc),
        )
        star = bpy.context.active_object
        star.name = f"milky_way_star_{i:03d}"
        star.rotation_euler[2] = math.radians(28.0)
        star.data.materials.append(band_mat)


def create_dashed_orbit(name, path_km, cfg, color, gap_center_km=None):
    pts = [Vector(km_to_bu(p, cfg)) for p in np.asarray(path_km)]
    if len(pts) < 2:
        return []
    dash = float(cfg["orbits"].get("dash_length_bu", 0.28))
    gap = float(cfg["orbits"].get("gap_length_bu", 0.18))
    period = dash + gap
    bevel = float(cfg["orbits"].get("line_radius_bu", 0.008))
    hide_radius_km = float(cfg["orbits"].get("hide_near_conjunction_km", 0.0))
    gap_center = Vector(km_to_bu(gap_center_km, cfg)) if gap_center_km is not None else None
    hide_radius_bu = hide_radius_km / float(cfg["scale"]["km_per_blender_unit"])
    mat = _mat_emission(f"{name}_orbit_material", color, 0.85)
    out = []
    current = []
    distance = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg_len = (b - a).length
        hidden = bool(
            gap_center is not None
            and hide_radius_bu > 0.0
            and (0.5 * (a + b) - gap_center).length < hide_radius_bu
        )
        draw_segment = (distance % period) < dash and not hidden
        if draw_segment:
            if not current:
                current.append(a)
            current.append(b)
        elif current:
            out.append(_curve_polyline(f"{name}_dash_{len(out):03d}", current, mat, bevel))
            current = []
        distance += seg_len
    if current:
        out.append(_curve_polyline(f"{name}_dash_{len(out):03d}", current, mat, bevel))
    return out


def _curve_polyline(name, points, mat, bevel_depth):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 1
    curve.bevel_depth = bevel_depth
    curve.bevel_resolution = 1
    spl = curve.splines.new("POLY")
    spl.points.add(len(points) - 1)
    for point, vec in zip(spl.points, points):
        point.co = (vec.x, vec.y, vec.z, 1.0)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def create_satellite_marker(name, color, cfg):
    """A bright emissive dot plus a larger faint halo so it reads as a glowing
    spacecraft beacon from a wide third-person shot, where a true-scale 15 m
    satellite would be far smaller than one pixel.

    The core radius is kept below the closest-approach separation so the two
    satellites still show a visible gap when they pass -- the point of the shot
    is that they image each other from ~100 km apart, not that they touch.
    """
    markers = cfg.get("markers", {})
    core_r = float(markers.get("radius_bu", 0.02))
    halo_scale = float(markers.get("halo_scale", 2.4))

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=core_r, location=(0, 0, 0))
    marker = bpy.context.active_object
    marker.name = name
    marker.data.materials.append(_mat_emission(f"{name}_emission", color, 9.0))

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=20, ring_count=10, radius=core_r * halo_scale, location=(0, 0, 0)
    )
    halo = bpy.context.active_object
    halo.name = f"{name}_halo"
    halo_color = (color[0], color[1], color[2], 0.14)
    halo.data.materials.append(_mat_emission(f"{name}_halo_emission", halo_color, 1.6))
    halo.parent = marker
    return marker


def _bounds_world(objs):
    coords = []
    for obj in objs:
        for corner in obj.bound_box:
            coords.append(obj.matrix_world @ Vector(corner))
    if not coords:
        return Vector((0, 0, 0)), 1.0
    xs = [v.x for v in coords]
    ys = [v.y for v in coords]
    zs = [v.z for v in coords]
    min_v = Vector((min(xs), min(ys), min(zs)))
    max_v = Vector((max(xs), max(ys), max(zs)))
    center = 0.5 * (min_v + max_v)
    span = max((max_v - min_v).x, (max_v - min_v).y, (max_v - min_v).z)
    return center, max(float(span), 1e-6)


def _center_parent_meshes(root, meshes, center):
    for obj in meshes:
        matrix = obj.matrix_world.copy()
        matrix.translation = matrix.translation - center
        obj.matrix_world = matrix
        obj.parent = root
        obj.matrix_parent_inverse = root.matrix_world.inverted()


def _create_schematic_jason(name, color, cfg):
    span = float(cfg.get("satellite_visuals", {}).get("fallback_span_bu", 0.075))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0))
    root = bpy.context.active_object
    root.name = name
    body_mat = _mat_principled(f"{name}_body", (0.82, 0.78, 0.68, 1.0), 0.2, 0.38)
    panel_mat = _mat_principled(f"{name}_panels", (0.04, 0.10, 0.25, 1.0), 0.0, 0.28)
    accent_mat = _mat_emission(f"{name}_accent", color, 0.55)

    def cube(part, loc, scale, mat):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = f"{name}_{part}"
        obj.dimensions = scale
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.data.materials.append(mat)
        obj.parent = root
        return obj

    cube("bus", (0, 0, 0), (span * 0.18, span * 0.13, span * 0.16), body_mat)
    cube("panel_left", (-span * 0.28, 0, 0), (span * 0.38, span * 0.025, span * 0.11), panel_mat)
    cube("panel_right", (span * 0.28, 0, 0), (span * 0.38, span * 0.025, span * 0.11), panel_mat)
    cube("antenna", (0, -span * 0.10, span * 0.12), (span * 0.06, span * 0.02, span * 0.06), accent_mat)
    return root


def create_satellite_visual(name, color, cfg):
    visual_cfg = cfg.get("satellite_visuals", {})
    model_path = _resolve_repo_path(visual_cfg.get("model_path"))
    target_span = float(visual_cfg.get("model_span_bu", visual_cfg.get("fallback_span_bu", 0.075)))
    if not model_path or not model_path.exists():
        print(f"[overview] Jason model unavailable for {name}; using schematic visual")
        return _create_schematic_jason(name, color, cfg)

    before = {obj.name for obj in bpy.data.objects}
    bpy.ops.import_scene.gltf(filepath=str(model_path))
    imported = [obj for obj in bpy.data.objects if obj.name not in before]
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not meshes:
        print(f"[overview] Jason model import produced no meshes for {name}; using schematic visual")
        for obj in imported:
            bpy.data.objects.remove(obj, do_unlink=True)
        return _create_schematic_jason(name, color, cfg)

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0))
    root = bpy.context.active_object
    root.name = name
    center, span = _bounds_world(meshes)
    _center_parent_meshes(root, meshes, center)
    root.scale = Vector((target_span / span,) * 3)
    for obj in imported:
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)
    return root


def create_camera(cfg):
    cam_cfg = cfg["camera"]
    bpy.ops.object.camera_add(location=(0, -18, 8))
    cam = bpy.context.active_object
    cam.name = "OverviewCamera"
    bpy.context.scene.camera = cam
    cam.data.lens = float(cam_cfg.get("focal_length_mm", 42.0))
    cam.data.sensor_width = float(cam_cfg.get("sensor_width_mm", 36.0))
    cam.data.clip_start = float(cam_cfg.get("clip_start", 0.01))
    cam.data.clip_end = float(cam_cfg.get("clip_end", 250.0))
    return cam


def look_at(obj, target):
    direction = Vector(target) - obj.location
    if direction.length < 1e-9:
        return
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _event_center_bu(cfg, scenario):
    """World-space midpoint (BU) of the two satellites at closest approach --
    the conjunction point the third-person camera frames on."""
    closest = int(scenario["closest_approach_frame"])
    j = Vector(km_to_bu(scenario["jason_eci_km"][closest], cfg))
    i = Vector(km_to_bu(scenario["inspector_eci_km"][closest], cfg))
    return 0.5 * (j + i)


def build_scene(cfg, scenario, resolution=None, preview=False):
    reset_scene()
    setup_render(cfg, resolution=resolution, preview=preview)
    create_space(cfg)
    create_star_field(cfg)
    earth, atmosphere = create_earth(cfg)
    cam = create_camera(cfg)

    # Both orbit paths are drawn so the viewer can see each satellite riding its
    # own distinct altitude/inclination path (510 km / 97.4 deg vs 550 km /
    # 53 deg). A small visual gap is left near conjunction so the overlay does
    # not read like the orbits physically intersect.
    jason_color = cfg["satellites"]["jason"]["color_rgba"]
    insp_color = cfg["satellites"]["inspector"]["color_rgba"]
    event_center = _event_center_bu(cfg, scenario)
    event_center_km = np.array([event_center.x, event_center.y, event_center.z]) * float(
        cfg["scale"]["km_per_blender_unit"]
    )
    create_dashed_orbit("Jason", scenario["jason_orbit_path_km"], cfg, jason_color, event_center_km)
    create_dashed_orbit("Inspector", scenario["inspector_orbit_path_km"], cfg, insp_color, event_center_km)

    # Each spacecraft is shown as the same visual-scale Jason-1 model so the
    # overview reads as two satellites approaching, not two abstract dots.
    jason_marker = create_satellite_visual("Jason_visual", jason_color, cfg)
    inspector_marker = create_satellite_visual("Inspector_visual", insp_color, cfg)

    return {
        "earth": earth,
        "atmosphere": atmosphere,
        "camera": cam,
        "jason_marker": jason_marker,
        "inspector_marker": inspector_marker,
        "event_center": event_center,
    }


def update_frame(scene_objects, cfg, scenario, render_frame_idx, total_render_frames, traj_idx):
    t = float(scenario["t"][traj_idx])
    earth = scene_objects["earth"]
    earth.rotation_euler[2] = float(cfg["earth"].get("rotation_rate_rad_s", 0.0)) * t

    jason_pos = km_to_bu(scenario["jason_eci_km"][traj_idx], cfg)
    insp_pos = km_to_bu(scenario["inspector_eci_km"][traj_idx], cfg)
    scene_objects["jason_marker"].location = Vector(jason_pos)
    scene_objects["inspector_marker"].location = Vector(insp_pos)
    jason_vel = Vector(scenario["jason_vel_eci_km_s"][traj_idx])
    insp_vel = Vector(scenario["inspector_vel_eci_km_s"][traj_idx])
    if jason_vel.length > 1e-9:
        scene_objects["jason_marker"].rotation_euler = jason_vel.normalized().to_track_quat("X", "Z").to_euler()
    if insp_vel.length > 1e-9:
        scene_objects["inspector_marker"].rotation_euler = insp_vel.normalized().to_track_quat("X", "Z").to_euler()

    # Third-person "conjunction cam": fixed external vantage aimed at the
    # conjunction point. The satellites move; the camera does not dolly or drift.
    cam = scene_objects["camera"]
    event_center = Vector(scene_objects["event_center"])
    radial_out = event_center.normalized() if event_center.length > 1e-6 else Vector((0, 0, 1))
    sun_dir = Vector(cfg["space"]["sun_direction_eci"]).normalized()

    elev = float(cfg["camera"].get("elevation_bias", 0.45))
    offset_dir = (radial_out + sun_dir * 0.35 + Vector((0, 0, elev))).normalized()

    d_far = float(cfg["camera"].get("distance_far_bu", 14.0))
    d_near = float(cfg["camera"].get("distance_near_bu", 9.5))
    dist = 0.5 * (d_far + d_near)

    azimuth = math.radians(float(cfg["camera"].get("azimuth_drift_deg", 0.0)))
    ca, sa = math.cos(azimuth), math.sin(azimuth)
    ox, oy, oz = offset_dir
    offset_dir = Vector((ox * ca - oy * sa, ox * sa + oy * ca, oz)).normalized()

    cam.location = event_center + offset_dir * dist
    look_at(cam, event_center)

    bpy.context.view_layer.update()
