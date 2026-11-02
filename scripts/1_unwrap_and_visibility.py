"""Step 1 (runs inside Blender).

Opens suzanne_project.blend (read-only), then:
  1. adds a proper UV layout ("Atlas") with Smart UV Project, keeping the camera-projected "UVMap",
  2. works out, for every corner of every face, how well the front camera saw it:
       - facing: cos of the angle between the surface normal and the direction to the camera
                 (1 = faces the camera head-on, 0 = edge-on, < 0 = faces away)
       - visible: whether the camera has a clear line of sight to that point (not hidden behind
                  another part of the head, e.g. the back of an ear)
  3. saves everything to mesh_data.npz for step 2, and the scene as suzanne_synthesis.blend.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b suzanne/suzanne_project.blend \
      --python scripts/1_unwrap_and_visibility.py
"""
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

OUT = Path(bpy.data.filepath).parent / 'synthesis'
OUT.mkdir(exist_ok=True)

obj = bpy.data.objects['Suzanne']
cam = bpy.data.objects['Camera']
me = obj.data

# --- 1. Proper UV layout -----------------------------------------------------
if 'Atlas' not in me.uv_layers:
    me.uv_layers.new(name='Atlas')
me.uv_layers.active = me.uv_layers['Atlas']

bpy.context.view_layer.objects.active = obj
obj.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.01)
bpy.ops.object.mode_set(mode='OBJECT')

# --- 2. How well did the camera see each point? ---------------------------
mw = obj.matrix_world
cam_pos = cam.matrix_world.translation
verts_w = [mw @ v.co for v in me.vertices]
normal_mat = mw.to_3x3().inverted().transposed()
vnormals_w = [(normal_mat @ v.normal).normalized() for v in me.vertices]
bvh = BVHTree.FromPolygons(verts_w, [p.vertices[:] for p in me.polygons])


def line_of_sight(point, normal):
    # Shoot a ray from the camera to a point nudged slightly off the surface;
    # if nothing is hit before reaching it, the camera can see it.
    target = point + normal * 1e-3
    direction = target - cam_pos
    dist = direction.length
    hit, _, _, hit_dist = bvh.ray_cast(cam_pos, direction.normalized(), dist)
    return hit is None or hit_dist >= dist - 2e-3


v_facing = np.array([n.dot((cam_pos - p).normalized()) for p, n in zip(verts_w, vnormals_w)], np.float32)
v_visible = np.array([line_of_sight(p, n) if f > 0 else False
                      for p, n, f in zip(verts_w, vnormals_w, v_facing)], np.float32)

# --- 3. Export triangles (each face split into a fan of triangles) ----------
atlas = me.uv_layers['Atlas'].data
proj = me.uv_layers['UVMap'].data
tri_atlas, tri_proj, tri_vert, tri_face = [], [], [], []
for poly in me.polygons:
    loops = list(poly.loop_indices)
    for i in range(1, len(loops) - 1):
        corner = (loops[0], loops[i], loops[i + 1])
        tri_atlas.append([atlas[l].uv[:] for l in corner])
        tri_proj.append([proj[l].uv[:] for l in corner])
        tri_vert.append([me.loops[l].vertex_index for l in corner])
        tri_face.append(poly.index)

tri_vert = np.array(tri_vert)
tri_pos = np.array([[verts_w[v][:] for v in t] for t in tri_vert], np.float32)
np.savez_compressed(
    OUT / 'mesh_data.npz',
    tri_atlas=np.array(tri_atlas, np.float32),
    tri_proj=np.array(tri_proj, np.float32),
    tri_facing=v_facing[tri_vert],
    tri_visible=v_visible[tri_vert],
    tri_pos=tri_pos,
    tri_face=np.array(tri_face),
    tri_vert=tri_vert,
    edges=np.array([e.vertices[:] for e in me.edges]),
    vert_facing=v_facing,
    vert_visible=v_visible,
)

bpy.ops.wm.save_as_mainfile(filepath=str(OUT / 'suzanne_synthesis.blend'), copy=True)
print(f'STEP1 OK: {len(tri_face)} triangles, '
      f'{v_visible.mean():.1%} of vertices visible, '
      f'{((v_facing > 0.5) & (v_visible > 0)).mean():.1%} seen well (within 60 deg)')
