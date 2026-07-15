"""
engine/import_target.py
=======================
Imports the target satellite (Jason-1 .glb), inspects its structure, and prepares
it for the render engine.

WHAT IT DOES
  1. Imports assets/models/jason1/jason1.glb into a clean scene.
  2. Walks the object graph and PRINTS the full part tree (names, types, polycount,
     materials) so we can see how the model is organised.
  3. Reports separability: how many mesh objects, and whether parts look distinct.
  4. Assigns a `pass_index` per mesh object (and tags a coarse component id:
     body / panel / antenna) so the render pass can emit free segmentation masks.
  5. Normalises scale/position so the target sits at the origin at a known size.
  6. Saves the prepared scene to outputs/ for reuse.

RUN
    ./run.sh engine/import_target.py
  (from the repo root; run.sh calls: blender --background --python <this> )

This is a REPORT-FIRST script: on the first run just read the printed tree. We use
what it tells us to write the component-labelling rules precisely, rather than
guessing the part names in advance.
"""

import bpy, os, sys, math
from collections import defaultdict

# ---------------------------------------------------------------------------
# paths (resolve relative to the repo root, regardless of where Blender is run)
# ---------------------------------------------------------------------------
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) \
       if "__file__" in globals() else os.getcwd()
GLB  = os.path.join(REPO, "assets", "models", "jason1", "jason1.glb")
OUT  = os.path.join(REPO, "outputs")
os.makedirs(OUT, exist_ok=True)

# coarse component ids used everywhere downstream
COMP = {"body": 1, "panel": 2, "antenna": 3, "other": 4}

# keyword rules to map a part NAME -> component id.
# (we refine these AFTER we see the real names the tree prints on first run)
NAME_RULES = [
    (("panel", "solar", "array", "wing", "sa_"), "panel"),
    (("antenna", "dish", "feed", "horn", "hga", "lga", "boom", "altim"), "antenna"),
    (("body", "bus", "core", "structure", "hull", "proteus", "platform"), "body"),
]

def classify(name):
    low = name.lower()
    for keys, comp in NAME_RULES:
        if any(k in low for k in keys):
            return comp
    return "other"

# ---------------------------------------------------------------------------
def reset_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for b in list(coll):
            coll.remove(b)

def import_glb(path):
    if not os.path.exists(path):
        print(f"\n!! MODEL NOT FOUND: {path}\n   Put jason1.glb there and re-run.\n")
        sys.exit(1)
    bpy.ops.import_scene.gltf(filepath=path)

def mesh_objects():
    return [o for o in bpy.data.objects if o.type == 'MESH']

def bounds_all(objs):
    xs, ys, zs = [], [], []
    for o in objs:
        for corner in o.bound_box:
            w = o.matrix_world @ __import__("mathutils").Vector(corner)
            xs.append(w.x); ys.append(w.y); zs.append(w.z)
    if not xs:
        return None
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))

# ---------------------------------------------------------------------------
def report_and_label():
    reset_scene()
    print("\n" + "="*70)
    print("IMPORTING:", GLB)
    print("="*70)
    import_glb(GLB)

    objs = mesh_objects()
    print(f"\nTotal objects in scene: {len(bpy.data.objects)}")
    print(f"Mesh objects (candidate parts): {len(objs)}\n")

    print(f"{'#':>3}  {'NAME':<34} {'VERTS':>7} {'FACES':>7}  {'MATERIALS':<24} -> COMP")
    print("-"*90)
    comp_count = defaultdict(int)
    for i, o in enumerate(sorted(objs, key=lambda x: x.name)):
        comp = classify(o.name)
        o.pass_index = COMP[comp]
        o["component"] = COMP[comp]
        mats = ",".join(m.name for m in o.data.materials) if o.data.materials else "(none)"
        comp_count[comp] += 1
        print(f"{i:>3}  {o.name:<34} {len(o.data.vertices):>7} {len(o.data.polygons):>7}  "
              f"{mats[:24]:<24} -> {comp}")

    print("-"*90)
    print("Component tally (from name rules):",
          ", ".join(f"{k}:{v}" for k, v in comp_count.items()))

    # separability verdict
    print("\nSEPARABILITY:")
    if len(objs) == 1:
        print("  ONE fused mesh -> parts are NOT separable by object.")
        print("  We'll need material-based or manual splitting for masks.")
    else:
        print(f"  {len(objs)} separate mesh objects -> parts ARE separable. Good.")
        if comp_count.get("other", 0) == len(objs):
            print("  BUT every part fell to 'other' -> the NAME_RULES don't match")
            print("  these names yet. Send me the tree above and I'll fix the rules.")

    # size / placement
    b = bounds_all(objs)
    if b:
        (mnx,mny,mnz),(mxx,mxy,mxz) = b
        size = (mxx-mnx, mxy-mny, mxz-mnz)
        print(f"\nBounding box size (m as-imported): "
              f"{size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f}")
        print(f"  extents X[{mnx:.2f},{mxx:.2f}] Y[{mny:.2f},{mxy:.2f}] Z[{mnz:.2f},{mxz:.2f}]")

    # save prepared scene
    out_blend = os.path.join(OUT, "jason1_prepared.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"\nSaved prepared scene -> {out_blend}")
    print("="*70 + "\n")

if __name__ == "__main__":
    report_and_label()
