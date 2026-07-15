"""
engine/build_inspector.py
=========================
Generate a simple inspector spacecraft in Blender (box body + two solar panels).
Used only for the wide orbital-overview panel in the demo — the camera never sees it.

Call build_inspector() from within a Blender Python session.
"""

import bpy
from mathutils import Vector


def _mat(name, color_rgba, metallic=0.3, roughness=0.4):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out  = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color_rgba
    bsdf.inputs["Metallic"].default_value   = metallic
    bsdf.inputs["Roughness"].default_value  = roughness
    mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_inspector(name="Inspector", body_size=(0.8, 1.2, 0.6), panel_half_span=1.5):
    """
    Create an inspector spacecraft collection at the world origin.
    body_size: (x, y, z) full extents in metres
    panel_half_span: half the panel span in metres (panels extend in ±X)
    Returns the Blender collection.
    """
    coll = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(coll)
    body_mat  = _mat(f"{name}_body_mat",  (0.20, 0.20, 0.25, 1.0), metallic=0.6)
    panel_mat = _mat(f"{name}_panel_mat", (0.03, 0.05, 0.30, 1.0), metallic=0.0, roughness=0.2)

    def _add(primitive_fn, loc, scale, mat):
        primitive_fn()
        obj = bpy.context.active_object
        obj.location = Vector(loc)
        obj.scale    = Vector(scale)
        bpy.ops.object.transform_apply(location=True, scale=True)
        obj.data.materials.append(mat)
        for c in list(bpy.context.scene.collection.objects):
            pass        # objects land in the scene collection by default
        coll.objects.link(obj)
        bpy.context.scene.collection.objects.unlink(obj)
        return obj

    bx, by, bz = [s / 2 for s in body_size]

    body = _add(bpy.ops.mesh.primitive_cube_add, (0, 0, 0), (bx, by, bz), body_mat)
    body.name = f"{name}_body"

    for side, x_off in (("L", -(bx + panel_half_span)), ("R", bx + panel_half_span)):
        p = _add(bpy.ops.mesh.primitive_plane_add,
                 (x_off, 0, 0),
                 (panel_half_span, by * 0.8, 0.01),
                 panel_mat)
        p.name = f"{name}_panel_{side}"

    return coll
