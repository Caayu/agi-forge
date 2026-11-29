"""Headless Blender inspection of an exported GLB. Runs INSIDE Blender:

  blender -b --factory-startup -P tools/blender/inspect_glb.py -- FILE.glb OUT_DIR

Imports the file with Blender's bundled glTF importer, reports what Blender
sees (counts, dimensions, orientation in Blender's Z-up / -Y-front frame) and
renders orthographic views with the Workbench engine. Writes
OUT_DIR/blender_inspection.json and OUT_DIR/blender_<view>.png.
This file is a standalone tool: it does not import agi_forge and is not
shipped with generated assets.
"""

import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
glb, out_dir = Path(argv[0]).resolve(), Path(argv[1]).resolve()
out_dir.mkdir(parents=True, exist_ok=True)

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

t0 = time.perf_counter()
bpy.ops.import_scene.gltf(filepath=str(glb))
import_s = time.perf_counter() - t0

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
deps = bpy.context.evaluated_depsgraph_get()
verts = []
n_verts = n_polys = n_tris = 0
for o in meshes:
    m = o.evaluated_get(deps).to_mesh()
    m.calc_loop_triangles()
    n_verts += len(m.vertices)
    n_polys += len(m.polygons)
    n_tris += len(m.loop_triangles)
    verts += [o.matrix_world @ v.co for v in m.vertices]
    o.evaluated_get(deps).to_mesh_clear()

lo = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
hi = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
height = hi.z - lo.z
# Blender convention: Z up, character front faces -Y. Toes reach further forward (-Y) than heels.
ankle = [v for v in verts if 0.06 * height < v.z - lo.z < 0.09 * height]
feet = [v for v in verts if v.z - lo.z < 0.04 * height]
c = (max(v.y for v in ankle) + min(v.y for v in ankle)) / 2
toe_reach, heel_reach = c - min(v.y for v in feet), max(v.y for v in feet) - c

# Orthographic Workbench renders.
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "MATERIAL"
scene.display.shading.show_cavity = True
scene.render.resolution_x, scene.render.resolution_y = 840, 1100
scene.render.film_transparent = False
scene.world = scene.world or bpy.data.worlds.new("World")
center = (lo + hi) / 2
cam_data = bpy.data.cameras.new("inspect_cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = height * 1.12
cam = bpy.data.objects.new("inspect_cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

views = {"front": 0.0, "three_quarter": 35.0, "side_left": 90.0, "back": 180.0}
renders, render_s = {}, {}
for name, yaw in views.items():
    a = math.radians(yaw)
    # Camera on the character's front (-Y) for yaw 0, orbiting toward the character's left (+X).
    pos = Vector((math.sin(a) * 5.0, -math.cos(a) * 5.0, 0.0)) + center
    cam.location = pos
    cam.rotation_euler = (math.radians(90), 0.0, a)
    scene.render.filepath = str(out_dir / f"blender_{name}.png")
    t = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    render_s[name] = round(time.perf_counter() - t, 3)
    renders[name] = Path(scene.render.filepath).name

report = {
    "blender_version": bpy.app.version_string,
    "glb": str(glb),
    "importer": "io_import_scene_gltf2 (bundled with Blender)",
    "import_s": round(import_s, 3),
    "mesh_objects": [o.name for o in meshes],
    "materials": sorted({s.material.name for o in meshes for s in o.material_slots if s.material}),
    "vertex_count": n_verts,
    "polygon_count": n_polys,
    "triangle_count": n_tris,
    "bbox_min_m": [round(x, 5) for x in lo],
    "bbox_max_m": [round(x, 5) for x in hi],
    "height_z_m": round(height, 5),
    "orientation": {
        "frame": "Blender Z-up, front -Y (glTF +Y-up/+Z-front converted by the importer)",
        "toe_reach_minus_y_m": round(toe_reach, 4),
        "heel_reach_plus_y_m": round(heel_reach, 4),
        "faces_minus_y": toe_reach > 1.3 * heel_reach,
        "feet_on_ground": abs(lo.z) < 1e-5,
    },
    "render_engine": scene.render.engine,
    "renders": renders,
    "render_s": render_s,
}
(out_dir / "blender_inspection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
print("AGI_FORGE_BLENDER_REPORT " + json.dumps(report))
