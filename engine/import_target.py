"""
engine/import_target.py
=======================
Imports the target satellite (Jason-1 .glb), inspects its structure, and prepares
it for the render engine.

WHAT IT DOES
  1. Imports assets/models/jason1/jason1.glb into a clean scene.
  2. Walks the object graph and PRINTS the full part tree (names, types, polycount,
     materials) so we can see how the model is organised.
  3. Reports per-material-slot classification using classify_material().
  4. Saves the prepared scene to outputs/ for reuse.

RUN
    ./run.sh engine/import_target.py
  (from the repo root; run.sh calls: blender --background --python <this> )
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

sys.path.insert(0, REPO)

# ---------------------------------------------------------------------------
# Material-name classification (matches engine/scene.py)
# ---------------------------------------------------------------------------
COMP = {"body": 1, "panel": 2, "antenna": 3, "other": 4}

MATERIAL_RULES = [
    (["solar panel", "solar panels"], "panel"),
    (["dish", "jmr", "doris", "trsr", "lra", "radiometer", "altim", "instrument"], "antenna"),
    (["main body", "foil", "engine base", "satellite_base", "satellite base", "square panel"], "body"),
    (["thruster", "steel panel", "bracket", "strut", "rim", "black surfaces", "grey", "white"], "other"),
]


def classify_material(mat_name):
    low = mat_name.lower()
    for keywords, comp in MATERIAL_RULES:
        if any(k in low for k in keywords):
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

    # ── per-object table with per-slot material classification ──
    print(f"{'#':>3}  {'OBJECT NAME':<38} {'SLOTS':>5}  MATERIAL SLOTS (name -> class)")
    print("-"*90)
    slot_tally = defaultdict(int)
    obj_tally  = defaultdict(int)

    for i, o in enumerate(sorted(objs, key=lambda x: x.name)):
        slot_lines = []
        for slot in o.material_slots:
            mat_name = slot.material.name if slot.material else "(none)"
            comp = classify_material(mat_name)
            slot_tally[comp] += 1
            slot_lines.append(f"{mat_name[:30]} -> {comp}")

        # Object-level label = most common slot component
        if slot_lines:
            from collections import Counter
            counts = Counter(
                classify_material(s.material.name if s.material else "")
                for s in o.material_slots
            )
            obj_comp = counts.most_common(1)[0][0]
        else:
            obj_comp = "other"
        obj_tally[obj_comp] += 1

        print(f"{i:>3}  {o.name:<38} {len(o.material_slots):>5}")
        for sl in slot_lines:
            print(f"       {'':38}        {sl}")

    print("-"*90)
    print(f"\nPer-object tally (majority vote): "
          + ", ".join(f"{k}:{v}" for k, v in obj_tally.items()))
    print(f"Per-material-slot tally:          "
          + ", ".join(f"{k}:{v}" for k, v in slot_tally.items()))

    # size / placement
    b = bounds_all(objs)
    if b:
        (mnx,mny,mnz),(mxx,mxy,mxz) = b
        size = (mxx-mnx, mxy-mny, mxz-mnz)
        print(f"\nBounding box size (Blender units as-imported): "
              f"{size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f}")
        print(f"  extents X[{mnx:.2f},{mxx:.2f}] Y[{mny:.2f},{mxy:.2f}] Z[{mnz:.2f},{mxz:.2f}]")

    # save prepared scene
    out_blend = os.path.join(OUT, "jason1_prepared.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    print(f"\nSaved prepared scene -> {out_blend}")
    print("="*70 + "\n")

if __name__ == "__main__":
    report_and_label()
