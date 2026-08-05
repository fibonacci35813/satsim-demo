"""
engine/render_sequence.py
=========================
Main Blender headless script.  Loads scenario.npz, renders every frame
(VIS + SEG + THERMAL) and writes labels.json with poses and 2-D keypoints.

Run from the repo root:
    ./run.sh engine/render_sequence.py
    ./run.sh engine/render_sequence.py -- --frames 10   # quick test (10 frames)

[HUMAN GATE] After running, open frame_0000_rgb.png:
  • Jason-1 should be visible, roughly centred, at correct scale (~covers 1/3 frame).
  • It should shrink as the sequence progresses (range 50→5 m means it gets bigger!
    closer = larger in frame — check frame_0270_rgb.png too).
  • Check frame_0000_seg.png: parts should be distinct colours (body=red, panels=blue,
    antenna/instruments=gold, other=grey).
  • Check a THERMAL frame: sunlit faces warm (yellow/red), shadowed faces cold (blue);
    frames 87-181 should be uniformly cold (eclipse).
  If frame_000 looks wrong (upside-down, target off-centre, wrong scale) STOP and
  report — adjust relay_pos sign convention or scale_factor before mass-render.
"""

import argparse, math
import bpy, os, sys, json, numpy as np
from mathutils import Euler, Quaternion, Vector

# ── bootstrap ──────────────────────────────────────────────────────────────────
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# Blender disables user site-packages; add them back so pip-installed deps work
import importlib, subprocess as _sp, site as _site
_user_site = _site.USER_SITE
if _user_site and _user_site not in sys.path:
    sys.path.append(_user_site)

# Install pyyaml + scipy into Blender's Python if not already present
for pkg in ("yaml:pyyaml", "scipy:scipy"):
    mod, pip_name = pkg.split(":")
    try:
        __import__(mod)
    except ImportError:
        _sp.run([sys.executable, "-m", "pip", "install", pip_name, "-q"], check=False)
        importlib.invalidate_caches()

import yaml
from engine.scene import (reset_scene, import_and_scale_target, setup_lights,
                           add_camera, build_material_sets)
from engine.render import render_frame
from engine.camera import (blender_cam_to_opencv, load_intrinsics,
                           load_camera_profile, list_camera_profiles,
                           project_points)
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root

# ── paths ──────────────────────────────────────────────────────────────────────
GLB      = os.path.join(REPO, "assets", "models", "jason1", "jason1.glb")
CFG_SCN  = os.path.join(REPO, "config", "scene.yaml")
CFG_SAT  = os.path.join(REPO, "config", "satellite.yaml")

# ── parse CLI arguments ────────────────────────────────────────────────────────
rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
ap.add_argument("--output-root", default=None)
ap.add_argument("--frames", type=int, default=None)
ap.add_argument("--camera", default=None)
ap.add_argument("--list-cameras", action="store_true")
ap.add_argument("--npz", default=None)
ap.add_argument("--frames-dir", default=None)
ap.add_argument("--force", action="store_true")
args = ap.parse_args(rest)

if args.list_cameras:
    print("\nAvailable cameras (config/cameras.yaml):")
    for name, desc in list_camera_profiles().items():
        print(f"  {name:<22} {desc}")
    print()
    sys.exit(0)

run_root = resolve_run_root(args.run_id, args.output_root)
ensure_run_tree(run_root)
NPZ = args.npz or os.path.join(run_root, "relative", "trajectory", "scenario.npz")
FRAMES = args.frames_dir or os.path.join(run_root, "relative", "frames")
LABELS = os.path.join(FRAMES, "labels.json")
os.makedirs(FRAMES, exist_ok=True)

# ── load configs ───────────────────────────────────────────────────────────────
with open(CFG_SCN) as f:
    scene_cfg = yaml.safe_load(f)
with open(CFG_SAT) as f:
    sat_cfg = yaml.safe_load(f)

scale_factor = float(sat_cfg["target_scale_factor"])
model_unit_scale = float(sat_cfg.get("model_unit_scale", 1.0))
kps_bu = np.array([[p["xyz"][0], p["xyz"][1], p["xyz"][2]]
                   for p in sat_cfg["keypoints"]], dtype=np.float64)
kp_names = [p["name"] for p in sat_cfg["keypoints"]]
# keypts_world is computed per-frame inside render_frame (rotated by target attitude)

K, W, H = load_intrinsics(CFG_SCN)

# ── load scenario ──────────────────────────────────────────────────────────────
if not os.path.exists(NPZ):
    raise FileNotFoundError(f"Relative scenario not found: {NPZ}")
data     = np.load(NPZ)
# support both key-name conventions (old: t/target_quat, new: times/tgt_quat)
times    = data["times"]       if "times"       in data else data["t"]
rel_pos  = data["rel_pos"]                               # Nx3 metres
tgt_quat = data["tgt_quat"]    if "tgt_quat"    in data else data["target_quat"]  # Nx4 [x,y,z,w]
sun      = data["sun"]                                   # Nx3
eclipse  = data["eclipse"].astype(bool)
ranges   = data["ranges"]
ranges_meas       = data["ranges_meas"]       if "ranges_meas"       in data else ranges.copy()
centroid_noise_px = float(data["centroid_noise_px"]) if "centroid_noise_px" in data else 0.0

# ── camera resolution: priority  1) --camera flag  2) npz K  3) scene.yaml ──
scene_cfg = dict(scene_cfg)   # shallow copy — we may patch focal_length / resolution
if args.camera is not None:
    # explicit --camera flag overrides everything
    K, W, H, cam_overrides = load_camera_profile(args.camera)
    scene_cfg.update(cam_overrides)
    fov = np.degrees(2 * np.arctan(W / 2 / K[0, 0]))
    print(f"Camera '{args.camera}': FOV {fov:.3f} deg  fx={K[0,0]:.0f} px  {W}×{H}")
elif "K" in data and "img_wh" in data:
    # scenario npz carries an embedded tracking-telescope K
    K  = data["K"].astype(np.float64)
    W, H = int(data["img_wh"][0]), int(data["img_wh"][1])
    _sw = 36.0
    fl_mm = float(K[0, 0]) * _sw / W
    scene_cfg["focal_length_mm"] = fl_mm
    scene_cfg["sensor_width_mm"] = _sw
    scene_cfg["resolution"]      = [W, H]
    fov = np.degrees(2 * np.arctan(W / 2 / K[0, 0]))
    print(f"Camera from npz: FOV {fov:.3f} deg  fx={K[0,0]:.0f} px  {W}×{H}")
# else K, W, H already loaded from scene.yaml above

if "rel_vel" in data:
    rel_vel = data["rel_vel"]
else:
    rel_vel = np.gradient(rel_pos, times, axis=0)

N = len(times) if args.frames is None else min(args.frames, len(times))
print(f"\n{'='*60}")
print(f"Run directory: {run_root}")
print(f"Scenario: {NPZ}")
print(f"Frames: {FRAMES}")
print(f"Rendering {N} frames  ({scene_cfg['resolution'][0]}×{scene_cfg['resolution'][1]})")
print(f"Target scale factor: {scale_factor:.5f}")
print(f"Model unit scale: {model_unit_scale:.5f}")
print(f"Render engine: {scene_cfg.get('render_engine', 'BLENDER_EEVEE_NEXT')}")
print(f"{'='*60}\n")


def _desired_camera_quat(pos_m, offset_deg=None):
    direction = -Vector(pos_m)
    q = direction.to_track_quat("-Z", "Y")
    if offset_deg:
        yaw = math.radians(float(offset_deg[0]))
        pitch = math.radians(float(offset_deg[1]))
        q = q @ Euler((pitch, yaw, 0.0), "XYZ").to_quaternion()
    return q


def _smooth_camera_quats(rel_positions, cfg):
    tracking_cfg = cfg.get("tracking", {})
    if not tracking_cfg.get("enabled", True):
        return [_desired_camera_quat(p) for p in rel_positions]
    alpha = float(tracking_cfg.get("smoothing_alpha", 0.28))
    alpha = max(0.02, min(1.0, alpha))
    acq_frames = max(1, int(tracking_cfg.get("acquisition_frames", 35)))
    offset0 = tracking_cfg.get("search_offset_deg", [0.0, 0.0])
    out = []
    current = None
    for i, pos in enumerate(rel_positions):
        gain = max(0.0, 1.0 - i / float(acq_frames)) ** 2
        desired = _desired_camera_quat(pos, [offset0[0] * gain, offset0[1] * gain])
        current = desired.copy() if current is None else current.slerp(desired, alpha)
        out.append(current.copy())
    return out


def _quat_xyzw(q):
    return [float(q.x), float(q.y), float(q.z), float(q.w)]


def _tracking_error_deg(pos_m, quat_xyzw):
    q = Quaternion((quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]))
    forward = q @ Vector((0, 0, -1))
    desired = -Vector(pos_m)
    if forward.length < 1e-9 or desired.length < 1e-9:
        return None
    forward.normalize()
    desired.normalize()
    dot = max(-1.0, min(1.0, float(forward.dot(desired))))
    return float(math.degrees(math.acos(dot)))


def _target_center_px(pos_m, quat_xyzw):
    R_cv, t_cv = blender_cam_to_opencv(pos_m, [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
    uv, valid = project_points(np.zeros((1, 3), dtype=np.float64), R_cv, t_cv, K, W, H)
    if not np.isfinite(uv[0]).all() or uv[0, 0] < -0.5:
        return None, False
    return [float(uv[0, 0]), float(uv[0, 1])], bool(valid[0])


def _metadata_for_frame(i, uv, valid, quat_xyzw):
    uv_arr = np.asarray(uv, dtype=np.float64)
    val_arr = np.asarray(valid, dtype=bool)
    valid_count = int(val_arr.sum())
    center, center_in_frame = _target_center_px(rel_pos[i], quat_xyzw)
    if center is not None:
        offset = [float(center[0] - W / 2.0), float(center[1] - H / 2.0)]
        offset_norm = float(np.linalg.norm(offset))
    else:
        offset = None
        offset_norm = None

    bbox = None
    if valid_count:
        pts = uv_arr[val_arr]
        bbox = [
            float(np.min(pts[:, 0])),
            float(np.min(pts[:, 1])),
            float(np.max(pts[:, 0])),
            float(np.max(pts[:, 1])),
        ]

    target_dim = float(sat_cfg.get("target_longest_dim_m", 0.0))
    angular_size = None
    if target_dim > 0 and ranges[i] > 0:
        angular_size = float(np.degrees(2.0 * np.arctan2(target_dim / 2.0, ranges[i])))

    capture_cfg = scene_cfg.get("capture", {})
    capture_frames = set(int(x) for x in capture_cfg.get("frame_indices", []))
    is_capture = bool(capture_cfg.get("enabled", True) and i in capture_frames)
    tracking_error = _tracking_error_deg(rel_pos[i], quat_xyzw)
    state = _acquisition_state(
        is_capture,
        center_in_frame or valid_count > 0,
        valid_count,
        offset_norm,
        tracking_error,
    )
    return {
        "acquisition_state": state,
        "target_center_px": center,
        "target_center_offset_px": offset,
        "target_visible": bool(center_in_frame or valid_count > 0),
        "valid_keypoint_count": valid_count,
        "target_angular_size_deg": angular_size,
        "target_bbox_xyxy": bbox,
        "relative_velocity_mps": float(np.linalg.norm(rel_vel[i])),
        "capture_frame": is_capture,
        "illumination_state": "ECLIPSE" if bool(eclipse[i]) else "SUNLIT",
        "camera_quat_xyzw": quat_xyzw,
        "camera_tracking_error_deg": tracking_error,
    }


def _acquisition_state(is_capture, visible, valid_count, offset_norm, tracking_error):
    if is_capture:
        return "CAPTURE"
    if not visible:
        return "SEARCHING"
    cfg = scene_cfg.get("acquisition", {})
    detected_min = int(cfg.get("detected_min_keypoints", 2))
    tracking_min = int(cfg.get("tracking_min_keypoints", 6))
    detected_offset = float(cfg.get("detected_offset_px", 420.0))
    tracking_offset = float(cfg.get("tracking_offset_px", 120.0))
    max_tracking_error = float(cfg.get("tracking_error_deg", 0.08))
    if (
        valid_count >= tracking_min
        and offset_norm is not None
        and offset_norm <= tracking_offset
        and (tracking_error is None or tracking_error <= max_tracking_error)
    ):
        return "TRACKING"
    if valid_count >= detected_min and (offset_norm is None or offset_norm <= detected_offset):
        return "ACQUIRING"
    return "DETECTED"

# ── build scene ────────────────────────────────────────────────────────────────
reset_scene()
objs, target_root, orig_mats, slot_comps_map = import_and_scale_target(
    GLB, scale_factor, model_unit_scale=model_unit_scale
)

# Print material-level tally for verification
from collections import defaultdict
from engine.scene import classify_material, COMP_INDEX
tally = defaultdict(int)
for o in objs:
    for slot in o.material_slots:
        mat_name = slot.material.name if slot.material else ""
        tally[classify_material(mat_name)] += 1
print("Material-slot classification tally:")
for comp in ("panel", "antenna", "body", "other"):
    print(f"  {comp:8s}: {tally[comp]}")
print()

sun_obj = setup_lights()
cam_obj = add_camera(scene_cfg)

# Inspector headlight: a camera-mounted fill so the target's camera-facing side
# stays lit through the target's tumble AND through orbital eclipse -- a real
# close-inspection craft carries its own illumination. Parented to the camera
# with identity local rotation, so its beam (-Z) always points at the target.
# Directional (SUN) so it does not fall off across the 200 m -> 12 m approach.
# Only affects the VIS pass; SEG and THERMAL use emission shaders and ignore it.
_headlight_energy = float(scene_cfg.get("headlight_energy", 2.5))
if _headlight_energy > 0.0:
    bpy.ops.object.light_add(type='SUN', location=(0, 0, 0))
    _headlight = bpy.context.active_object
    _headlight.name = "InspectorHeadlight"
    _headlight.parent = cam_obj
    _headlight.rotation_euler = (0.0, 0.0, 0.0)
    _headlight.data.energy = _headlight_energy
    _headlight.data.angle = math.radians(3.0)
    _headlight.data.color = (0.9, 0.95, 1.0)

seg_slot_mats, therm_slot_store = build_material_sets(objs, slot_comps_map)
camera_quats = _smooth_camera_quats(rel_pos[:N], scene_cfg)

# ── render loop ────────────────────────────────────────────────────────────────
labels = []
for i in range(N):
    ecl_flag = bool(eclipse[i])
    range_txt = f"{ranges[i] / 1000.0:.1f}km" if ranges[i] >= 1000 else f"{ranges[i]:.1f}m"
    print(f"  frame {i:04d}/{N-1}  range={range_txt}  eclipse={'YES' if ecl_flag else 'no '}")

    uv, valid = render_frame(
        frame_idx      = i,
        rel_pos        = rel_pos[i].tolist(),
        target_quat    = tgt_quat[i].tolist(),
        sun_dir        = sun[i].tolist(),
        is_eclipse     = ecl_flag,
        objs           = objs,
        target_root    = target_root,
        cam_obj        = cam_obj,
        sun_obj        = sun_obj,
        orig_mats      = orig_mats,
        seg_slot_mats  = seg_slot_mats,
        therm_slot_store = therm_slot_store,
        slot_comps_map = slot_comps_map,
        scene_cfg      = scene_cfg,
        kps_bu         = kps_bu,
        scale_factor   = scale_factor,
        K=K, W=W, H=H,
        out_dir        = FRAMES,
        camera_quat_xyzw = _quat_xyzw(camera_quats[i]),
    )

    # inject centroid noise into 2D keypoints (only perturbs valid projections)
    _rng = np.random.default_rng(i)
    uv_arr   = np.array(uv,    dtype=np.float64)
    val_arr  = np.array(valid, dtype=bool)
    uv_meas  = uv_arr.copy()
    if centroid_noise_px > 0 and val_arr.any():
        noise = _rng.normal(0, centroid_noise_px, uv_arr.shape)
        uv_meas[val_arr] = uv_arr[val_arr] + noise[val_arr]

    camera_quat_xyzw = _quat_xyzw(camera_quats[i])
    frame_meta = _metadata_for_frame(i, uv, valid, camera_quat_xyzw)

    labels.append(dict(
        frame            = i,
        time_s           = float(times[i]),
        range_m          = float(ranges[i]),
        range_meas_m     = float(ranges_meas[i]),
        rel_pos_m        = rel_pos[i].tolist(),
        target_quat_xyzw = tgt_quat[i].tolist(),
        sun_dir          = sun[i].tolist(),
        eclipse          = ecl_flag,
        keypoints_2d     = uv,
        keypoints_2d_meas = uv_meas.tolist(),
        keypoints_valid  = valid,
        keypoint_names   = kp_names,
        **frame_meta,
    ))

with open(LABELS, "w") as f:
    json.dump(labels, f, indent=2)

print(f"\nDone.  Saved {N*3} images + {LABELS}")
