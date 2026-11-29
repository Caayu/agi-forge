"""Headless Blender inspection of an exported GLB. Runs INSIDE Blender:

  blender -b --factory-startup -P tools/blender/inspect_glb.py -- FILE.glb OUT_DIR [--ortho-scale M] [--texture]

Imports the file with Blender's bundled glTF importer, reports what Blender
sees (counts, dimensions, orientation in Blender's Z-up / -Y-front frame, UV
layers, images) and renders orthographic Workbench views of the body and the
face. Writes OUT_DIR/blender_inspection.json and OUT_DIR/blender_<view>.png.

--ortho-scale M  fixed body framing: camera window M metres tall with the floor
                 5 cm above the bottom edge (same scale for every character, so
                 heights are comparable across a contact sheet). Default: fit.
--texture        shade with the material's image texture (UV checker GLBs);
                 otherwise one fixed neutral colour, identical for all characters.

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
ortho_fixed = float(argv[argv.index("--ortho-scale") + 1]) if "--ortho-scale" in argv else None
use_texture = "--texture" in argv
out_dir.mkdir(parents=True, exist_ok=True)

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

t0 = time.perf_counter()
bpy.ops.import_scene.gltf(filepath=str(glb))
import_s = time.perf_counter() - t0

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
deps = bpy.context.evaluated_depsgraph_get()
verts = []
n_verts = n_polys = n_tris = n_loops = 0
uv_layers, uv_min, uv_max = set(), [1e9, 1e9], [-1e9, -1e9]
for o in meshes:
    m = o.evaluated_get(deps).to_mesh()
    m.calc_loop_triangles()
    n_verts += len(m.vertices)
    n_polys += len(m.polygons)
    n_tris += len(m.loop_triangles)
    n_loops += len(m.loops)
    verts += [o.matrix_world @ v.co for v in m.vertices]
    for layer in m.uv_layers:
        uv_layers.add(layer.name)
        for d in layer.data:
            uv_min = [min(uv_min[0], d.uv[0]), min(uv_min[1], d.uv[1])]
            uv_max = [max(uv_max[0], d.uv[0]), max(uv_max[1], d.uv[1])]
    o.evaluated_get(deps).to_mesh_clear()

lo = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
hi = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
height = hi.z - lo.z
unique_positions = len({(round(v.x, 7), round(v.y, 7), round(v.z, 7)) for v in verts})
# Blender convention: Z up, character front faces -Y. Toes reach further forward (-Y) than heels.
ankle = [v for v in verts if 0.06 * height < v.z - lo.z < 0.09 * height]
feet = [v for v in verts if v.z - lo.z < 0.04 * height]
c = (max(v.y for v in ankle) + min(v.y for v in ankle)) / 2
toe_reach, heel_reach = c - min(v.y for v in feet), max(v.y for v in feet) - c

# Orthographic Workbench renders with fixed lighting and colour.
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
shading = scene.display.shading
shading.light = "STUDIO"
shading.show_cavity = True
shading.cavity_type = "WORLD"
if use_texture:
    shading.color_type = "TEXTURE"
else:
    shading.color_type = "SINGLE"
    shading.single_color = (0.80, 0.66, 0.56)
scene.render.film_transparent = False
scene.view_settings.view_transform = "Standard"
scene.world = scene.world or bpy.data.worlds.new("World")
cam_data = bpy.data.cameras.new("inspect_cam")
cam_data.type = "ORTHO"
cam = bpy.data.objects.new("inspect_cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

body_center = (lo + hi) / 2
if ortho_fixed:
    body_center = Vector((0.0, body_center.y, lo.z + ortho_fixed / 2 - 0.05))
body_scale = ortho_fixed or height * 1.12
# Face framing: a 0.34 m window centred 0.13 m below the top of the head, at the head's depth.
head = [v for v in verts if v.z > hi.z - 0.25]
head_y = (min(v.y for v in head) + max(v.y for v in head)) / 2
face_center = Vector((0.0, head_y, hi.z - 0.13))
face_scale = 0.34

views = {
    "front": (0.0, body_center, body_scale),
    "three_quarter": (35.0, body_center, body_scale),
    "side_left": (90.0, body_center, body_scale),
    "back": (180.0, body_center, body_scale),
    "face_front": (0.0, face_center, face_scale),
    "face_three_quarter": (35.0, face_center, face_scale),
    "face_side_left": (90.0, face_center, face_scale),
    "face_three_quarter_right": (-35.0, face_center, face_scale),
}
renders, render_s = {}, {}
for name, (yaw, center, scale) in views.items():
    scene.render.resolution_x, scene.render.resolution_y = (600, 900) if not name.startswith("face") else (600, 600)
    cam_data.ortho_scale = scale
    a = math.radians(yaw)
    # Camera on the character's front (-Y) for yaw 0, orbiting toward the character's left (+X).
    cam.location = Vector((math.sin(a) * 5.0, -math.cos(a) * 5.0, 0.0)) + center
    cam.rotation_euler = (math.radians(90), 0.0, a)
    scene.render.filepath = str(out_dir / f"blender_{name}.png")
    t = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    render_s[name] = round(time.perf_counter() - t, 3)
    renders[name] = Path(scene.render.filepath).name

images = [{"name": im.name, "size": list(im.size), "packed": im.packed_file is not None} for im in bpy.data.images
          if im.type == "IMAGE"]
report = {
    "blender_version": bpy.app.version_string,
    "glb": glb.name,
    "importer": "io_import_scene_gltf2 (bundled with Blender)",
    "import_s": round(import_s, 3),
    "mesh_objects": [o.name for o in meshes],
    "materials": sorted({s.material.name for o in meshes for s in o.material_slots if s.material}),
    "vertex_count": n_verts,
    "unique_vertex_positions": unique_positions,
    "polygon_count": n_polys,
    "triangle_count": n_tris,
    "loop_count": n_loops,
    "uv_layers": sorted(uv_layers),
    "uv_bounds_blender": {"min": [round(x, 6) for x in uv_min], "max": [round(x, 6) for x in uv_max]} if uv_layers else None,
    "uv_bounds_note": "Blender stores V up (v_blender = 1 - t_gltf); the importer converts",
    "images": images,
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
    "shading": {"light": "STUDIO (factory default studio light)", "color": "TEXTURE" if use_texture else "SINGLE (0.80, 0.66, 0.56)",
                "cavity": True},
    "framing": {"body_ortho_scale_m": round(body_scale, 4), "body_fixed": bool(ortho_fixed),
                "face_ortho_scale_m": face_scale, "face_center_below_top_m": 0.13},
    "renders": renders,
    "render_s": render_s,
}
(out_dir / "blender_inspection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
print("AGI_FORGE_BLENDER_REPORT " + json.dumps(report))
