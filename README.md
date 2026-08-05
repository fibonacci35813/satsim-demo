# satsim-demo

High-fidelity closed-inspection demo: an inspector spacecraft images Jason-1 in
visible and thermal bands, fuses the bands, segments components, projects
keypoints, and evaluates relative pose.

The demo tells a four-part story and keeps the simulations independent:

- Scene 1 (overview) uses Earth-centred kilometre-scale coordinates. A
  fixed third-person "conjunction cam" shows JASON-1 (550 km / 53 deg) and the
  INSPECTOR (510 km / 97.4 deg) each riding its own orbit and slowly converging
  to their true propagated closest approach (~84 km) over Earth. The rendered
  clip uses only the central 10% of the propagated encounter window, so the
  orbital motion reads slowly while the camera does not zoom or drift. The
  closest approach is *searched for by propagation*
  (`dynamics.global_orbits.find_closest_approach`), not hand-tuned.
- Scene 2a (long-range acquisition) renders the *same* Jason-1 asset through a
  narrow-FOV "telescope" from ~100 km, so the target is a small, dim, only-just
  resolved object. A sensor HUD adds a track-lock box, range/closing readout,
  and a magnified optical-zoom inset. This is the imaging at the ~100 km
  conjunction range.
- Scene 2b (close inspection) uses target-centred metre-scale coordinates: the
  inspector then closes in and images Jason from metres away, which is what
  makes component segmentation, keypoints, and pose estimation possible.
- Scene 3 uses the sensor and perception outputs generated from Scene 2b.

Do not place a physically scaled Earth into the metre-scale inspection scene.

## Quick Preview

```bash
python orchestrator/run_all.py \
  --run-id jason_dual_scene_v1 \
  --preview \
  --final-story
```

Preview mode renders fewer frames and writes to:

```text
outputs/demo_runs/jason_dual_scene_v1/
```

## Full Render

```bash
python orchestrator/run_all.py \
  --run-id jason_dual_scene_v1 \
  --final-story \
  --force
```

Set `BLENDER=/path/to/blender` if `blender` is not on `PATH`.

## Regenerate Only Scene 1

Overview trajectory:

```bash
python dynamics/global_orbits.py \
  --run-id jason_dual_scene_v1
```

Overview Blender frames and video:

```bash
blender --background --python engine/render_overview.py -- \
  --run-id jason_dual_scene_v1 \
  --frames 180 \
  --fps 24
```

Short overview preview:

```bash
blender --background --python engine/render_overview.py -- \
  --run-id jason_dual_scene_v1 \
  --preview \
  --force
```

## Regenerate Only Scene 2a (Long-Range Acquisition)

```bash
blender --background --python engine/render_acquisition.py -- \
  --run-id jason_dual_scene_v1 \
  --frames 72

python demo/make_long_range.py \
  --run-id jason_dual_scene_v1
```

## Regenerate Only Scene 2b (Close Inspection)

Relative trajectory:

```bash
python dynamics/trajectory.py \
  --run-id jason_dual_scene_v1 \
  --no-plot
```

Sensor rendering:

```bash
blender --background --python engine/render_sequence.py -- \
  --run-id jason_dual_scene_v1 \
  --frames 80
```

Fusion:

```bash
python fusion/fuse_sequence.py \
  --run-id jason_dual_scene_v1
```

PnP evaluation:

```bash
python perception/pnp.py \
  --run-id jason_dual_scene_v1 \
  --source gt
```

Camera POV video:

```bash
python demo/make_camera_pov.py \
  --run-id jason_dual_scene_v1 \
  --preview
```

## Rebuild Scene 3 And Final Video

```bash
python demo/make_perception_outputs.py \
  --run-id jason_dual_scene_v1 \
  --preview
```

```bash
python demo/make_final_story.py \
  --run-id jason_dual_scene_v1 \
  --preview \
  --force
```

## Output Directory

Every run is isolated under:

```text
outputs/demo_runs/<run_id>/
```

The main files are:

```text
overview/trajectory/overview_scenario.npz
overview/frames/
overview/orbital_overview.mp4
relative/trajectory/scenario.npz
relative/frames/frame_####_{rgb,thermal,seg,fused}.png
relative/frames/labels.json
relative/perception/pnp_results.json
demo/camera_pov.mp4
demo/perception_outputs.mp4
demo/final_story.mp4
demo/final_story_preview.mp4
demo/final_story_thumbnail.png
metadata/run_manifest.json
```

Old outputs are not overwritten unless the same run ID is reused and `--force`
is supplied.

## Validation

Run non-Blender validation:

```bash
python validate/test_dual_scene.py
python validate/test_fusion.py --synthetic
python dynamics/global_orbits.py --validate-only
```

Human visual checks after rendering:

- Earth texture orientation or procedural placeholder appearance.
- Orbit-line visibility and label readability.
- Visual-only satellite scale, fixed camera framing, and conjunction orbit gaps
  in the overview scene.
- Camera smoothness and Jason visibility in the camera POV.
- Reticle alignment and tracking indicators.
- RGB, thermal, segmentation, fused, keypoint, and pose synchronization.
- Final transition timing.
