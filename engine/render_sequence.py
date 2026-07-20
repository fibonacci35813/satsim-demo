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

import bpy, os, sys, json, numpy as np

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
from engine.camera import load_intrinsics

# ── paths ──────────────────────────────────────────────────────────────────────
GLB      = os.path.join(REPO, "assets", "models", "jason1", "jason1.glb")
NPZ      = os.path.join(REPO, "outputs", "trajectory", "scenario.npz")
FRAMES   = os.path.join(REPO, "outputs", "frames")
LABELS   = os.path.join(FRAMES, "labels.json")
CFG_SCN  = os.path.join(REPO, "config", "scene.yaml")
CFG_SAT  = os.path.join(REPO, "config", "satellite.yaml")
os.makedirs(FRAMES, exist_ok=True)

# ── parse --frames CLI argument ────────────────────────────────────────────────
max_frames = None
argv = sys.argv
if "--" in argv:
    rest = argv[argv.index("--") + 1:]
    if "--frames" in rest:
        max_frames = int(rest[rest.index("--frames") + 1])

# ── load configs ───────────────────────────────────────────────────────────────
with open(CFG_SCN) as f:
    scene_cfg = yaml.safe_load(f)
with open(CFG_SAT) as f:
    sat_cfg = yaml.safe_load(f)

scale_factor = float(sat_cfg["target_scale_factor"])
kps_bu = np.array([[p["xyz"][0], p["xyz"][1], p["xyz"][2]]
                   for p in sat_cfg["keypoints"]], dtype=np.float64)
kp_names = [p["name"] for p in sat_cfg["keypoints"]]
# keypts_world is computed per-frame inside render_frame (rotated by target attitude)

K, W, H = load_intrinsics(CFG_SCN)

# ── load scenario ──────────────────────────────────────────────────────────────
data     = np.load(NPZ)
times    = data["t"]
rel_pos  = data["rel_pos"]           # Nx3 metres
tgt_quat = data["target_quat"]       # Nx4 [x,y,z,w]
sun      = data["sun"]               # Nx3
eclipse  = data["eclipse"].astype(bool)
ranges   = data["ranges"]

N = len(times) if max_frames is None else min(max_frames, len(times))
print(f"\n{'='*60}")
print(f"Rendering {N} frames  ({scene_cfg['resolution'][0]}×{scene_cfg['resolution'][1]})")
print(f"Target scale factor: {scale_factor:.5f}")
print(f"Render engine: {scene_cfg.get('render_engine', 'BLENDER_EEVEE_NEXT')}")
print(f"{'='*60}\n")

# ── build scene ────────────────────────────────────────────────────────────────
reset_scene()
objs, target_root, orig_mats, slot_comps_map = import_and_scale_target(GLB, scale_factor)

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
seg_slot_mats, therm_slot_store = build_material_sets(objs, slot_comps_map)

# ── render loop ────────────────────────────────────────────────────────────────
labels = []
for i in range(N):
    ecl_flag = bool(eclipse[i])
    print(f"  frame {i:04d}/{N-1}  range={ranges[i]:.1f}m  "
          f"eclipse={'YES' if ecl_flag else 'no '}")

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
    )

    labels.append(dict(
        frame        = i,
        time_s       = float(times[i]),
        range_m      = float(ranges[i]),
        rel_pos_m    = rel_pos[i].tolist(),
        target_quat_xyzw = tgt_quat[i].tolist(),
        sun_dir      = sun[i].tolist(),
        eclipse      = ecl_flag,
        keypoints_2d = uv,
        keypoints_valid = valid,
        keypoint_names  = kp_names,
    ))

with open(LABELS, "w") as f:
    json.dump(labels, f, indent=2)

print(f"\nDone.  Saved {N*3} images + {LABELS}")
