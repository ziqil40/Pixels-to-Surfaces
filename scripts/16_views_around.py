"""Step 16 (runs inside Blender): cameras that go around the model in small steps.

For filling a texture view by view (step 17), each new view should already know about half of
what it sees. The 6 views of step 7 are too far apart for that, so this step sets up more views:
the front, then steps around the head (left and right in turn), then top and bottom.
  around    - 10 views, 45-degree steps
  around30  - 14 views, 30-degree steps

Saves, in <model>/<view set>/ (the same files step 7 makes in <model>/multiview/):
  inputs/view{k}_gray.png, inputs/view{k}_mask.png   - gray render and exact outline
  inputs/view{k}_own.png                             - (with own=<texture>) the model with its own texture,
                                                       lit the same way: the answer key for step 18
  views_data.npz, views.json                         - per-vertex image position, facing and
                                                       visibility for every view; the view list
Step 10 then adds the depth maps and the per-pixel UV lookups.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b suzanne/synthesis/suzanne_synthesis.blend \
      --python scripts/16_views_around.py -- suzanne Suzanne [around30]
  /Applications/Blender.app/Contents/MacOS/Blender -b spot/synthesis/spot.blend \
      --python scripts/16_views_around.py -- spot Spot around own=spot/download/spot/spot_texture.png
  /Applications/Blender.app/Contents/MacOS/Blender -b suzanne/synthesis/suzanne_synthesis.blend \
      --python scripts/10_shape_maps.py -- suzanne/around Suzanne
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(bpy.data.filepath).resolve().parent.parent.parent
args = sys.argv[sys.argv.index('--') + 1:]
OWN = next((ROOT / a[4:] for a in args if a.startswith('own=')), None)
args = [a for a in args if not a.startswith('own=')]
MODEL, OBJ = args[0], args[1]
VIEW_SETS = {                                           # name, azimuth, elevation; in painting order
    'around': [('front', 0, 0), ('front left', 45, 0), ('front right', 315, 0), ('left side', 90, 0),
               ('right side', 270, 0), ('back left', 135, 0), ('back right', 225, 0), ('back', 180, 0),
               ('top', 0, 80), ('bottom', 0, -80)],
    'around30': [('front', 0, 0), ('front left 30°', 30, 0), ('front right 30°', 330, 0), ('front left 60°', 60, 0),
                 ('front right 60°', 300, 0), ('left side', 90, 0), ('right side', 270, 0), ('back left 120°', 120, 0),
                 ('back right 120°', 240, 0), ('back left 150°', 150, 0), ('back right 150°', 210, 0),
                 ('back', 180, 0), ('top', 0, 80), ('bottom', 0, -80)],
}
SET = args[2] if len(args) > 2 else 'around'
VIEWS = VIEW_SETS[SET]
OUT = ROOT / MODEL / SET
(OUT / 'inputs').mkdir(parents=True, exist_ok=True)

scene = bpy.context.scene
obj = bpy.data.objects[OBJ]
cam = bpy.data.objects['Camera']
light = bpy.data.objects['Light']
obj.rotation_euler = (0, 0, 0)
bpy.context.view_layer.update()
dist = json.loads((ROOT / MODEL / 'synthesis' / 'view_coverage.json').read_text())['camera_distance']
light_offset = cam.matrix_world.inverted() @ light.matrix_world.translation   # light, seen from the camera


def place_camera(az_deg, el_deg):
    # Exactly as in step 7: on a sphere around the origin, pointing at it, the light moving along
    az, el = math.radians(az_deg), math.radians(el_deg)
    pos = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * dist
    cam.location = pos
    cam.rotation_euler = (-pos).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    light.location = cam.matrix_world @ light_offset
    bpy.context.view_layer.update()


def render(path, transparent=False):
    scene.render.film_transparent = transparent
    scene.render.image_settings.color_mode = 'RGBA' if transparent else 'RGB'
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


gray = bpy.data.materials.new('around_gray')            # Blender's default plain gray
if bpy.app.version < (5, 0, 0):
    gray.use_nodes = True
own = None
if OWN:                                                 # the model's own texture, as in step 11
    own = bpy.data.materials.new('around_own')
    if bpy.app.version < (5, 0, 0):
        own.use_nodes = True
    nodes, links = own.node_tree.nodes, own.node_tree.links
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(OWN), check_existing=True)
    uv = nodes.new('ShaderNodeUVMap')
    uv.uv_map = 'Atlas'
    links.new(uv.outputs['UV'], tex.inputs['Vector'])
    links.new(tex.outputs['Color'], next(n for n in nodes if n.type == 'BSDF_PRINCIPLED').inputs['Base Color'])
obj.data.materials.clear()
obj.data.materials.append(gray)
scene.render.image_settings.file_format = 'PNG'

me = obj.data
mw = obj.matrix_world
normal_mat = mw.to_3x3().inverted().transposed()
verts = [mw @ v.co for v in me.vertices]
normals = [(normal_mat @ v.normal).normalized() for v in me.vertices]
bvh = BVHTree.FromPolygons(verts, [p.vertices[:] for p in me.polygons])
nv = len(verts)
coords = np.zeros((len(VIEWS), nv, 2), np.float32)
facing = np.zeros((len(VIEWS), nv), np.float32)
visible = np.zeros((len(VIEWS), nv), np.float32)

for k, (name, az, el) in enumerate(VIEWS):
    place_camera(az, el)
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
    render(OUT / 'inputs' / f'view{k + 1}_gray.png')
    render(OUT / 'inputs' / f'view{k + 1}_mask.png', transparent=True)
    if own:
        obj.data.materials[0] = own
        render(OUT / 'inputs' / f'view{k + 1}_own.png')
        obj.data.materials[0] = gray
    print(f'view {k + 1} ({name}): az {az}, el {el}')

np.savez_compressed(OUT / 'views_data.npz', coords=coords, facing=facing, visible=visible)
(OUT / 'views.json').write_text(json.dumps(
    [{'view': k + 1, 'name': name, 'azimuth': az, 'elevation': el} for k, (name, az, el) in enumerate(VIEWS)], indent=2))
print('STEP16 OK')
