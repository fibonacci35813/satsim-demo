# satsim-demo

High-fidelity closed-inspection demo: an inspector spacecraft flies a physically
propagated far->near approach toward a target (Jason-1), imaging it in visible +
thermal, fusing the two bands, and segmenting/characterizing its parts.

## Pipeline (folder = stage)
1. dynamics/    - CW relative orbital motion + Euler attitude + eclipse geometry
2. engine/      - Blender sensor: import target, build inspector, render VIS + TIR
3. fusion/      - TSIFSD pixel-level visible/thermal fusion
4. perception/  - segmentation (parts) + keypoints + PnP pose
   orchestrator/- the loop that owns the clock (open-loop / precompute-then-render)
   demo/        - multi-panel playback (orbital view | VIS | TIR | fused | seg)
   validate/    - no-Blender math checks (numpy renderer, fusion test)
   config/      - all tunable numbers (camera, orbit, keypoints) outside the code

## Conventions
- OpenCV camera model; P_cam = R @ P_model + t
- Target = Jason-1 (assets/models/jason1/jason1.glb), separable parts -> free masks
- Inspector = generated in code (engine/build_inspector.py)
- Demo is OPEN-LOOP: trajectory precomputed, then rendered frame-by-frame

## Run
- Blender scripts:  ./run.sh engine/import_target.py
- Validators:       python validate/test_fusion.py
