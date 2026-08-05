# Synthetic-Data Engine (`datagen/`)

A domain-randomized generator for detection / segmentation / pose-estimation
training data of the Jason-1 target. It is **fully isolated** from the demo
pipeline: it reuses the Jason asset and the scene/segmentation/thermal helpers in
`engine/` read-only, and writes only to `outputs/datagen/<dataset-id>/`. Nothing
under `outputs/demo_runs/` or the demo configs is touched.

## Run

```bash
python datagen/build_dataset.py --dataset-id demo --num-samples 200
# faster iteration:
python datagen/build_dataset.py --dataset-id smoke --num-samples 8
# re-roll only the sensor effects on existing renders (no Blender):
python datagen/sensor_effects.py --dataset-id demo
```

Set `BLENDER=/path/to/blender` if `blender` is not on `PATH`. Randomization
ranges live in [`randomize.yaml`](randomize.yaml); every sampled value is
recorded per-frame so the set is reproducible from `seed`.

## Output layout

```text
outputs/datagen/<dataset-id>/
  raw/{rgb,seg,normal}/    clean Blender renders (rgb=RGBA; normal=world normal)
  images/<stem>.jpg        final visible frame (background + sensor effects)
  thermal/<stem>.png       final thermal frame
  masks/<stem>.png         ground-truth component segmentation (aligned)
  labels.jsonl             one JSON record per sample (geometry + sensor)
  contact_sheet.png        visual overview
  dataset_manifest.json
```

Each `labels.jsonl` record carries: camera intrinsics `K`; `pose`
(target-in-camera `R`/`t`, quaternion, camera position); `geometry` (distance,
az/el/roll, phase angle, pointing offset); `illumination` (eclipse, sun vector,
phase); `appearance` (degradation, MLI); `keypoints[]` (uv + in_frame + occluded
+ visible); `segmentation` (bbox, per-component pixel counts, fill fraction); and
`sensor` (background, lens distortion, PSF, motion blur, JPEG quality, thermal
downscale).

## Two stages

1. **`render_samples.py`** (Blender) — randomizes the *scene* and renders three
   aligned passes. SEG/THERMAL use a Standard view transform so the emission-coded
   class/temperature colours are preserved.
2. **`sensor_effects.py`** (CPython) — composites the background and applies the
   imaging-chain effects. Lens distortion is applied to RGB, mask, thermal, and
   the keypoint coordinates *together*, so labels stay aligned.

## Feature coverage vs. the requested list

Covered now (randomized per sample and logged):

- **Geometry/viewing** — distance→pixel size, focal/FOV, az/el/roll viewpoint,
  target orientation, pointing error, position in frame, partial clipping,
  self-occlusion (viewpoint-driven), keypoint occlusion labels.
- **Illumination** — sun direction, phase angle (incl. backlit/silhouette),
  shadowed vs illuminated, eclipse, earthshine fill; specular glints emerge from
  the metallic/MLI materials.
- **Background** — pure black, stars, Earth limb, full Earth (real NASA texture),
  brightness/contrast variation.
- **Visible-camera** — PSF blur, motion blur, defocus, jitter, exposure, gain,
  shot noise, read noise, dark current, quantisation, JPEG artifacts, lens
  distortion, vignetting, hot/dead pixels, bloom.
- **Target appearance** — albedo/roughness/metallic jitter, MLI specular,
  degradation/ageing (CAD-to-real gap).
- **Thermal** — synthesised per-pixel from a world-normal pass: solar loading =
  dot(surface-normal, sun) drives real gradients across surfaces, on top of
  per-component base temperatures (antenna hottest, panels coolest) and a cold
  eclipse relaxation; then detector downscale (IFOV), thermal blur, NETD noise,
  saturation and dead pixels, rendered with an ironbow (INFERNO) IR palette.
- **Label quality** — accurate intrinsics, explicit pose convention
  (`R_target_in_cam`, `t` in metres), segmentation classes, keypoint
  visibility/occlusion, component pixel counts, visible↔thermal↔mask alignment.

Not yet modelled (documented as extensions): deployment-state changes (panels/
antennas are fixed in the CAD), physically-simulated thermal inertia / internal
heat (temperatures are a per-component analytic proxy), true PSF from an optical
prescription, and multiple nearby objects in-frame.
