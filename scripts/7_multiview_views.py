"""Step 7 (runs inside Blender): set up the 6-view experiment.

Uses the 6 camera positions from the coverage study (view_coverage.json), all at the same
distance as the original camera and pointing at Suzanne. The light moves with each camera,
keeping the same position relative to it as in the front view, so every view is lit the same way.

For each view it saves, in suzanne/multiview/:
  inputs/view{k}_gray.png    - untextured gray render: the image to give Gemini
  inputs/view{k}_mask.png    - exact outline of the model in that view (for the outline check)
  standin_unlit/view{k}.png  - the final fur texture rendered with no lighting (test data:
                               a perfectly consistent texture, so the views should agree)
  standin_lit/view{k}.png    - the same texture with lighting (test data: how much the views
                               differ from lighting alone)
and views_data.npz: for every vertex and every view, where it lands in the image, how
directly it faces the camera, and whether anything blocks the view.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b suzanne/synthesis/suzanne_synthesis.blend \
      --python scripts/7_multiview_views.py
"""
import json
import math
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SYN = Path(bpy.data.filepath).parent
MV = SYN.parent / 'multiview'
for sub in ['inputs', 'standin_unlit', 'standin_lit', 'gemini_side']:
    (MV / sub).mkdir(parents=True, exist_ok=True)
NAMES = ['front', 'back, from below', 'top', 'right side', 'left side', 'back, from above']

scene = bpy.context.scene
obj = bpy.data.objects['Suzanne']
cam = bpy.data.objects['Camera']
light = bpy.data.objects['Light']
obj.rotation_euler = (0, 0, 0)
bpy.context.view_layer.update()

coverage = json.loads((SYN / 'view_coverage.json').read_text())
views = coverage['greedy_from_front'][:6]
dist = coverage['camera_distance']
light_offset = cam.matrix_world.inverted() @ light.matrix_world.translation   # light, seen from the camera


def place_camera(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    pos = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * dist
    cam.location = pos
    cam.rotation_euler = (-pos).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    light.location = cam.matrix_world @ light_offset
    bpy.context.view_layer.update()


def material(name, image=None, lit=True):
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    if image is None:
        return mat                                   # Blender's default plain gray
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(image), check_existing=True)
    uv = nodes.new('ShaderNodeUVMap')
    uv.uv_map = 'Atlas'
    links.new(uv.outputs['UV'], tex.inputs['Vector'])
    if lit:
        bsdf = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
        links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    else:
        out = next(n for n in nodes if n.type == 'OUTPUT_MATERIAL')
        emit = nodes.new('ShaderNodeEmission')
        links.new(tex.outputs['Color'], emit.inputs['Color'])
        links.new(emit.outputs['Emission'], out.inputs['Surface'])
    return mat


MATERIALS = {
    'gray': material('mv_gray'),
    'lit': material('mv_lit', SYN / 'texture_v3_surface.png', lit=True),
    'unlit': material('mv_unlit', SYN / 'texture_v3_surface.png', lit=False),
}


def render(mat_key, path, transparent=False):
    obj.data.materials.clear()
    obj.data.materials.append(MATERIALS[mat_key])
    scene.render.film_transparent = transparent
    scene.render.image_settings.color_mode = 'RGBA' if transparent else 'RGB'
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


# --- Per-vertex data for every view ---------------------------------------------------
me = obj.data
mw = obj.matrix_world
normal_mat = mw.to_3x3().inverted().transposed()
verts = [mw @ v.co for v in me.vertices]
normals = [(normal_mat @ v.normal).normalized() for v in me.vertices]
bvh = BVHTree.FromPolygons(verts, [p.vertices[:] for p in me.polygons])
nv = len(verts)
coords = np.zeros((6, nv, 2), np.float32)
facing = np.zeros((6, nv), np.float32)
visible = np.zeros((6, nv), np.float32)

for k, view in enumerate(views):
    place_camera(view['azimuth'], view['elevation'])
    cam_pos = cam.matrix_world.translation.copy()
    for i, (p, n) in enumerate(zip(verts, normals)):
        c = world_to_camera_view(scene, cam, p)
        coords[k, i] = (c.x, c.y)
        to_cam = cam_pos - p
        facing[k, i] = n.dot(to_cam.normalized())
        if facing[k, i] > 0:
            target = p + n * 1e-3
            direction = target - cam_pos
            hit, _, _, hit_dist = bvh.ray_cast(cam_pos, direction.normalized(), direction.length)
            visible[k, i] = hit is None or hit_dist >= direction.length - 2e-3
    n = k + 1
    render('gray', MV / 'inputs' / f'view{n}_gray.png')
    render('gray', MV / 'inputs' / f'view{n}_mask.png', transparent=True)
    render('lit', MV / 'standin_lit' / f'view{n}.png')
    render('unlit', MV / 'standin_unlit' / f'view{n}.png')
    print(f'view {n} ({NAMES[k]}): az {view["azimuth"]}, el {view["elevation"]}')

np.savez_compressed(MV / 'views_data.npz', coords=coords, facing=facing, visible=visible)
(MV / 'views.json').write_text(json.dumps(
    [{'view': k + 1, 'name': NAMES[k], 'azimuth': v['azimuth'], 'elevation': v['elevation']}
     for k, v in enumerate(views)], indent=2))
print('STEP7 OK')
