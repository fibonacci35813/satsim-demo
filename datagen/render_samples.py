"""
Synthetic-data engine -- stage 1 (Blender): clean multi-modal renders + labels.

For each sample this randomizes the *scene* nuisance variables (viewpoint,
distance/pixel-size, target attitude, pointing error / clipping, sun direction,
eclipse, phase angle, material appearance) and renders three aligned passes:

    raw/rgb/sample_####.png       RGBA, target on alpha (background added later)
    raw/seg/sample_####.png       component segmentation (emission, on black)
    raw/thermal/sample_####.png   thermal proxy (emission, on black)

and appends one JSON record per sample to labels_geometry.jsonl with intrinsics,
pose, 2D keypoints + visibility/occlusion, component pixel counts, target bbox,
phase angle and every sampled parameter. Sensor-domain effects (blur, noise,
exposure, thermal detector, backgrounds, ...) are applied afterwards by
datagen/sensor_effects.py so they can be re-rolled without re-rendering.

Run:
    blender --background --python datagen/render_samples.py -- \
        --dataset-id demo --num-samples 24
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

try:
    import bpy
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Blender Python is required for datagen/render_samples.py") from exc

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import importlib
import site as _site

_user_site = _site.USER_SITE
if _user_site and _user_site not in sys.path:
    sys.path.append(_user_site)

for pkg in ("yaml:pyyaml", "PIL:pillow", "scipy:scipy"):
    mod, pip_name = pkg.split(":")
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", pip_name, "-q"], check=False)
        importlib.invalidate_caches()

import numpy as np
import yaml
from mathutils import Vector
from scipy.spatial.transform import Rotation

from engine.scene import (
    SEG_COLORS,
    build_material_sets,
    import_and_scale_target,
    reset_scene,
    restore_orig_mats,
    swap_material_slots,
)

GLB = REPO / "assets" / "models" / "jason1" / "jason1.glb"
CFG_SAT = REPO / "config" / "satellite.yaml"
CFG_RANDOM = REPO / "datagen" / "randomize.yaml"


# ── sampling helpers ──────────────────────────────────────────────────────────
def _u(rng, lo_hi):
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


def _random_unit(rng):
    v = rng.normal(size=3)
    return v / (np.linalg.norm(v) + 1e-9)


def _dir_from_az_el(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def _K_from(focal_mm, sensor_mm, W, H):
    fx = fy = focal_mm / sensor_mm * W
    return np.array([[fx, 0, W / 2.0], [0, fy, H / 2.0], [0, 0, 1.0]], dtype=np.float64)


def _camera_extrinsics(cam_obj):
    q = cam_obj.rotation_quaternion
    R_bl = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    flip = np.diag([1.0, -1.0, -1.0])
    R_cv = flip @ R_bl.T
    t_cv = -R_cv @ np.array(cam_obj.location)
    return R_cv, t_cv


# ── scene setup that persists across samples ──────────────────────────────────
def _collect_principled(objs):
    """List of (input_socket, original_value) for Base Color/Roughness/Metallic
    of every original material, so appearance can be jittered and reset."""
    store = []
    seen = set()
    for o in objs:
        for slot in o.material_slots:
            mat = slot.material
            if not mat or mat.name in seen or not mat.use_nodes:
                continue
            seen.add(mat.name)
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if not bsdf:
                continue
            for key in ("Base Color", "Roughness", "Metallic"):
                if key in bsdf.inputs:
                    store.append((bsdf.inputs[key], tuple(bsdf.inputs[key].default_value)
                                  if key == "Base Color" else float(bsdf.inputs[key].default_value)))
    return store


def _apply_appearance(store, rng, cfg):
    a = cfg["appearance"]
    darken = _u(rng, a["degradation_darkening"])
    mli = _u(rng, a["mli_specular_boost"])
    for socket, orig in store:
        if socket.name == "Base Color":
            jit = 1.0 + rng.uniform(-a["albedo_jitter"], a["albedo_jitter"], size=3)
            r, g, b, al = orig
            socket.default_value = (
                float(np.clip(r * jit[0] * (1 - darken), 0, 1)),
                float(np.clip(g * jit[1] * (1 - darken), 0, 1)),
                float(np.clip(b * jit[2] * (1 - darken), 0, 1)),
                al,
            )
        elif socket.name == "Roughness":
            socket.default_value = float(np.clip(orig + rng.uniform(-a["roughness_jitter"], a["roughness_jitter"]), 0, 1))
        elif socket.name == "Metallic":
            socket.default_value = float(np.clip(orig + rng.uniform(-a["metallic_jitter"], a["metallic_jitter"]) + mli, 0, 1))
    return dict(degradation_darkening=darken, mli_specular_boost=mli)


def _setup_render(scene, W, H, samples, transparent):
    scene.render.resolution_x = int(W)
    scene.render.resolution_y = int(H)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    scene.render.film_transparent = transparent
    scene.render.engine = "BLENDER_EEVEE"
    try:
        scene.eevee.taa_render_samples = samples
    except AttributeError:
        pass


def _make_sun():
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 0))
    sun = bpy.context.active_object
    sun.name = "DR_Sun"
    sun.data.angle = math.radians(0.53)
    return sun


def _make_fill():
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 0))
    fill = bpy.context.active_object
    fill.name = "DR_Earthshine"
    fill.data.color = (0.45, 0.6, 1.0)
    fill.data.energy = 0.0
    return fill


def _make_normal_material():
    """Emission material that outputs the world-space shading normal encoded as
    colour (N*0.5+0.5). The thermal field is then synthesised per-pixel in post
    from this normal (solar loading = dot(normal, sun)) plus the component id
    from the SEG mask -- giving real surface gradients instead of one flat
    temperature per mesh object."""
    mat = bpy.data.materials.new("DR_Normal")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vm = nt.nodes.new("ShaderNodeVectorMath")
    vm.operation = "MULTIPLY_ADD"
    vm.inputs[1].default_value = (0.5, 0.5, 0.5)
    vm.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geo.outputs["Normal"], vm.inputs[0])
    nt.links.new(vm.outputs[0], emit.inputs["Color"])
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


# ── per-sample geometry / label computation ───────────────────────────────────
def _seg_stats(seg_path, W, H):
    from PIL import Image

    arr = np.asarray(Image.open(seg_path).convert("RGB"), dtype=np.int16)
    lum = arr.sum(axis=2)
    fg = lum > 24
    counts = {}
    comp_names = {1: "body", 2: "panel", 3: "antenna", 4: "other"}
    palette = {cid: np.array([int(c * 255) for c in col[:3]]) for cid, col in SEG_COLORS.items()}
    fg_idx = np.argwhere(fg)
    if len(fg_idx) == 0:
        return dict(bbox_xyxy=None, area_px=0, component_px={v: 0 for v in comp_names.values()},
                    fill_fraction=0.0)
    ys, xs = fg_idx[:, 0], fg_idx[:, 1]
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    fg_cols = arr[fg]
    dists = np.stack([np.abs(fg_cols - palette[cid]).sum(axis=1) for cid in (1, 2, 3, 4)], axis=1)
    nearest = np.argmin(dists, axis=1)
    for k, cid in enumerate((1, 2, 3, 4)):
        counts[comp_names[cid]] = int((nearest == k).sum())
    return dict(bbox_xyxy=bbox, area_px=int(fg.sum()),
                component_px=counts, fill_fraction=float(fg.sum()) / (W * H))


def _keypoints(kps_bu, scale_factor, R_target, cam_obj, K, W, H):
    from engine.camera import project_points

    kp_local = np.asarray(kps_bu, dtype=np.float64) * scale_factor
    kp_world = (R_target @ kp_local.T).T
    R_cv, t_cv = _camera_extrinsics(cam_obj)
    uv, valid = project_points(kp_world, R_cv, t_cv, K, W, H)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    cam_loc = np.array(cam_obj.location)
    occluded = []
    for i in range(len(kp_world)):
        d = Vector(kp_world[i]) - Vector(cam_loc)
        dist = d.length
        if dist < 1e-6:
            occluded.append(False)
            continue
        hit, loc, _, _, _, _ = bpy.context.scene.ray_cast(depsgraph, Vector(cam_loc), d.normalized())
        occluded.append(bool(hit and (Vector(loc) - Vector(cam_loc)).length < dist - 0.02))
    return uv, valid, occluded, R_cv, t_cv


def parse_args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", default="demo")
    ap.add_argument("--num-samples", type=int, default=24)
    ap.add_argument("--output-root", default=str(REPO / "outputs" / "datagen"))
    ap.add_argument("--config", default=str(CFG_RANDOM))
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    sat = yaml.safe_load(open(CFG_SAT))
    scale_factor = float(sat["target_scale_factor"]) * float(sat.get("model_unit_scale", 1.0))
    kp_scale = float(sat["target_scale_factor"])  # keypoints use pre-model_unit scale
    kps_bu = [k["xyz"] for k in sat["keypoints"]]
    kp_names = [k["name"] for k in sat["keypoints"]]

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)

    ds_root = Path(args.output_root) / args.dataset_id
    for sub in ("raw/rgb", "raw/seg", "raw/normal"):
        (ds_root / sub).mkdir(parents=True, exist_ok=True)

    reset_scene()
    objs, target_root, orig_mats, slot_comps_map = import_and_scale_target(
        str(GLB), float(sat["target_scale_factor"]), model_unit_scale=float(sat.get("model_unit_scale", 1.0))
    )
    principled = _collect_principled(objs)
    seg_slot_mats, _therm_unused = build_material_sets(objs, slot_comps_map)
    normal_mat = _make_normal_material()
    slot_counts = {o.name: len(orig_mats[o.name]) for o in objs}
    sun = _make_sun()
    fill = _make_fill()
    bpy.ops.object.camera_add(location=(0, -30, 0))
    cam = bpy.context.active_object
    cam.name = "DR_Cam"
    cam.data.sensor_fit = "HORIZONTAL"
    bpy.context.scene.camera = cam
    scene = bpy.context.scene
    # Standard (no tone-mapping) view transform: the SEG/THERMAL passes are
    # emission-coded data, so a filmic/AGX transform would desaturate the class
    # colours toward grey and break component classification. The visible pass
    # gets its photographic exposure/gain/noise from datagen/sensor_effects.py.
    try:
        scene.view_settings.view_transform = "Standard"
    except Exception:
        pass

    g = cfg["geometry"]
    il = cfg["illumination"]
    W, H = int(g["resolution"][0]), int(g["resolution"][1])

    labels_path = ds_root / "labels_geometry.jsonl"
    n = int(args.num_samples)
    print(f"[datagen] rendering {n} samples -> {ds_root}")
    with open(labels_path, "w") as lf:
        for i in range(n):
            # ── sample geometry ──
            dist = _u(rng, g["distance_m"])
            focal = _u(rng, g["focal_length_mm"])
            sensor = float(g["sensor_width_mm"])
            az, el, roll = _u(rng, g["azimuth_deg"]), _u(rng, g["elevation_deg"]), _u(rng, g["roll_deg"])
            cam_dir = _dir_from_az_el(az, el)
            cam.location = Vector(cam_dir * dist)
            cam.data.lens = focal
            cam.data.sensor_width = sensor

            # target attitude
            if g.get("random_target_attitude", True):
                R_target = Rotation.random(random_state=rng).as_matrix()
            else:
                R_target = np.eye(3)
            q = Rotation.from_matrix(R_target).as_quat()  # xyzw
            target_root.rotation_mode = "QUATERNION"
            target_root.rotation_quaternion = (q[3], q[0], q[1], q[2])

            # look-at with pointing error (off-centre / clipping)
            up = Vector((0, 0, 1))
            fwd = (-Vector(cam.location)).normalized()
            right = fwd.cross(up).normalized()
            true_up = right.cross(fwd).normalized()
            half_w = dist * (sensor / 2.0) / focal
            offx = _u(rng, g["pointing_offset_frac"])
            if rng.random() < g.get("clip_probability", 0.0):
                offx = max(offx, 0.75)
            ang = rng.uniform(0, 2 * math.pi)
            look = Vector((0, 0, 0)) + right * (half_w * offx * math.cos(ang)) + true_up * (half_w * offx * math.sin(ang))
            direction = look - Vector(cam.location)
            rot = direction.to_track_quat("-Z", "Y")
            rot_roll = Rotation.from_rotvec(np.array(fwd) * math.radians(roll))
            cam.rotation_mode = "QUATERNION"
            base_q = Rotation.from_quat([rot.x, rot.y, rot.z, rot.w])
            comp = rot_roll * base_q
            cq = comp.as_quat()
            cam.rotation_quaternion = (cq[3], cq[0], cq[1], cq[2])

            # ── illumination ──
            eclipse = rng.random() < il.get("eclipse_probability", 0.0)
            sun_vec = _random_unit(rng)  # target -> sun
            sun.rotation_mode = "QUATERNION"
            srot = Vector(-sun_vec).to_track_quat("-Z", "Y")  # -Z shines toward target
            sun.rotation_quaternion = srot
            sun.data.energy = 0.0 if eclipse else _u(rng, il["sun_energy"])
            use_fill = eclipse or (rng.random() < il.get("earthshine_probability", 0.0))
            if use_fill:
                fdir = _random_unit(rng)
                fill.rotation_mode = "QUATERNION"
                fill.rotation_quaternion = Vector(-fdir).to_track_quat("-Z", "Y")
                fill.data.energy = _u(rng, il["earthshine_energy"])
            else:
                fill.data.energy = 0.0
            cam_vec = np.array(cam.location) / (np.linalg.norm(cam.location) + 1e-9)  # target -> cam
            phase_deg = float(math.degrees(math.acos(np.clip(np.dot(sun_vec, cam_vec), -1, 1))))

            appearance = _apply_appearance(principled, rng, cfg)

            bpy.context.view_layer.update()
            K = _K_from(focal, sensor, W, H)

            stem = f"sample_{i:04d}"
            rgb_path = ds_root / "raw" / "rgb" / f"{stem}.png"
            seg_path = ds_root / "raw" / "seg" / f"{stem}.png"
            nrm_path = ds_root / "raw" / "normal" / f"{stem}.png"

            # ── VIS (transparent so background is chosen later) ──
            restore_orig_mats(objs, orig_mats)
            _setup_render(scene, W, H, samples=16, transparent=True)
            scene.render.filepath = str(rgb_path)
            bpy.ops.render.render(write_still=True)

            # ── SEG (black bg) ──
            for o in objs:
                m = seg_slot_mats.get(o.name, [])
                if m:
                    swap_material_slots(o, m)
            _setup_render(scene, W, H, samples=1, transparent=False)
            scene.render.filepath = str(seg_path)
            bpy.ops.render.render(write_still=True)

            # ── NORMAL pass (black bg): world-normal encoded as colour, used to
            #     synthesise a per-pixel thermal field in post ──
            for o in objs:
                swap_material_slots(o, [normal_mat] * slot_counts[o.name])
            scene.render.filepath = str(nrm_path)
            bpy.ops.render.render(write_still=True)

            # ── labels ──
            restore_orig_mats(objs, orig_mats)  # so ray_cast uses real geometry
            bpy.context.view_layer.update()
            uv, valid, occluded, R_cv, t_cv = _keypoints(kps_bu, kp_scale, R_target, cam, K, W, H)
            seg_stats = _seg_stats(seg_path, W, H)
            R_tc = (R_cv @ R_target)
            rec = dict(
                sample=i, stem=stem,
                intrinsics=dict(K=K.tolist(), width=W, height=H,
                                focal_length_mm=focal, sensor_width_mm=sensor),
                geometry=dict(distance_m=dist, azimuth_deg=az, elevation_deg=el, roll_deg=roll,
                              pointing_offset_frac=offx, phase_angle_deg=phase_deg),
                pose=dict(R_target_world=R_target.tolist(),
                          target_quat_xyzw=q.tolist(),
                          R_target_in_cam=R_tc.tolist(),
                          t_target_in_cam_m=t_cv.tolist(),
                          camera_position_m=list(cam.location)),
                illumination=dict(eclipse=bool(eclipse), sun_vec_target_to_sun=sun_vec.tolist(),
                                  sun_energy=float(sun.data.energy),
                                  earthshine_energy=float(fill.data.energy),
                                  phase_angle_deg=phase_deg),
                appearance=appearance,
                keypoints=[dict(id=j, name=kp_names[j], uv=[float(uv[j][0]), float(uv[j][1])],
                                in_frame=bool(valid[j]), occluded=bool(occluded[j]),
                                visible=bool(valid[j] and not occluded[j]))
                           for j in range(len(kps_bu))],
                segmentation=seg_stats,
                num_keypoints_visible=int(sum(1 for j in range(len(kps_bu)) if valid[j] and not occluded[j])),
            )
            lf.write(json.dumps(rec) + "\n")
            print(f"[datagen] sample {i:04d}  d={dist:5.1f}m  phase={phase_deg:5.1f}deg  "
                  f"ecl={int(eclipse)}  fill_frac={seg_stats['fill_fraction']:.3f}  "
                  f"kp_vis={rec['num_keypoints_visible']}")

    manifest = dict(dataset_id=args.dataset_id, num_samples=n, seed=seed,
                    resolution=[W, H], config=cfg,
                    features_covered_render=[
                        "distance/pixel-size", "viewpoint az/el/roll", "target attitude",
                        "pointing error / clipping", "sun direction", "phase angle", "eclipse",
                        "earthshine fill", "material albedo/roughness/metallic (CAD gap)",
                        "MLI specular", "degradation", "segmentation classes", "keypoints 2D",
                        "keypoint visibility+occlusion", "component pixel counts", "target bbox"])
    (ds_root / "render_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[datagen] geometry labels -> {labels_path}")
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    raise SystemExit(main(argv))
