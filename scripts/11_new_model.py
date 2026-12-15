"""Step 11 (runs inside Blender): set up another model for the 6-view experiment.

Starts from Suzanne's scene (same camera, light and render settings), swaps Suzanne for the new
model, and prepares everything steps 8-10 need, in <name>/:
  - the model turned to face the front camera, centered, scaled to Suzanne's size, smoothed and
    subdivided once; its own UV layout is kept and renamed "Atlas"
  - 6 views picked the same way as for Suzanne (step 5): start from the front, then repeatedly
    add the position that sees the most surface not yet seen clearly
  - multiview/inputs/view{k}_gray.png and view{k}_mask.png, plus standin_lit/ and standin_unlit/
    renders of the model's own texture (a perfectly consistent texture, for comparison)
  - multiview/views.json, views_data.npz, camera_distance.json; synthesis/mesh_data.npz,
    atlas_raster.npz, view_coverage.json, and synthesis/<name>.blend

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b suzanne/synthesis/suzanne_synthesis.blend \
      --python scripts/11_new_model.py -- spot/download/spot/spot_quadrangulated.obj spot 180 \
      spot/download/spot/spot_texture.png
Arguments: mesh file, model name, turn around the vertical axis (degrees), texture (optional).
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
MESH, NAME, TURN = ROOT / args[0], args[1], float(args[2])
TEXTURE = ROOT / args[3] if len(args) > 3 else None
SYN, MV = ROOT / NAME / 'synthesis', ROOT / NAME / 'multiview'
for d in [SYN, MV / 'inputs', MV / 'standin_lit', MV / 'standin_unlit']:
    d.mkdir(parents=True, exist_ok=True)
N = 1024                 # UV atlas size, as for Suzanne
CLEAR_COS = 0.5          # "seen clearly": within 60 degrees of head-on (step 5)
N_CANDIDATES = 200

scene = bpy.context.scene
cam, light = bpy.data.objects['Camera'], bpy.data.objects['Light']
suzanne = bpy.data.objects['Suzanne']
suzanne.rotation_euler = (0, 0, 0)
bpy.context.view_layer.update()
size = max(suzanne.dimensions)
cam_dist = cam.matrix_world.translation.length
light_offset = cam.matrix_world.inverted() @ light.matrix_world.translation
home = cam.matrix_world.copy(), light.matrix_world.copy()     # restored before saving
bpy.data.objects.remove(suzanne)

# --- Bring in the model ------------------------------------------------------------------
bpy.ops.wm.obj_import(filepath=str(MESH))
obj = bpy.context.selected_objects[0]
obj.name = obj.data.name = NAME.capitalize()
obj.rotation_euler.z += math.radians(TURN)
bpy.context.view_layer.objects.active = obj
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
corners = np.array([v.co[:] for v in obj.data.vertices])
center = (corners.min(0) + corners.max(0)) / 2
scale = size / (corners.max(0) - corners.min(0)).max()
for v in obj.data.vertices:
    v.co = (Vector(v.co) - Vector(center)) * scale
sub = obj.modifiers.new('subdivide', 'SUBSURF')
sub.levels = sub.render_levels = 1
bpy.ops.object.modifier_apply(modifier=sub.name)
for p in obj.data.polygons:
    p.use_smooth = True
obj.data.uv_layers[0].name = 'Atlas'
me = obj.data
bpy.context.view_layer.update()


def position(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * cam_dist


def view_name(az, el):
    if el > 60:
        return 'top'
    if el < -60:
        return 'bottom'
    side = ['front', 'left side', 'back', 'right side'][int(((az + 45) % 360) // 90)]
    return side + (', from above' if el > 25 else ', from below' if el < -25 else '')


# --- Pick 6 views, as in step 5 -----------------------------------------------------------
verts = [v.co.copy() for v in me.vertices]
vnorm = [v.normal.copy() for v in me.vertices]
V, NRM = np.array([v[:] for v in verts]), np.array([n[:] for n in vnorm])
bvh = BVHTree.FromPolygons(verts, [p.vertices[:] for p in me.polygons])
tris = np.array([(p.vertices[0], p.vertices[i], p.vertices[i + 1])
                 for p in me.polygons for i in range(1, len(p.vertices) - 1)])
P = V[tris]
area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
area /= area.sum()


def sees(cam_pos):
    # Per vertex: how directly it faces the camera, and whether the camera's view of it is clear
    c = np.array(cam_pos[:])
    to_cam = c - V
    facing = (NRM * to_cam).sum(1) / np.linalg.norm(to_cam, axis=1)
    visible = np.zeros(len(V), np.float32)
    for i in np.flatnonzero(facing > 0):
        target = verts[i] + vnorm[i] * 1e-3
        direction = target - cam_pos
        hit, _, _, hit_dist = bvh.ray_cast(cam_pos, direction.normalized(), direction.length)
        visible[i] = hit is None or hit_dist >= direction.length - 2e-3
    return facing.astype(np.float32), visible


def clear_triangles(cam_pos):
    facing, visible = sees(cam_pos)
    return (facing[tris].mean(1) > CLEAR_COS) & (visible[tris].mean(1) > 0.5)


golden = math.pi * (3 - math.sqrt(5))
cands = [(0.0, 0.0)]
for i in range(N_CANDIDATES):
    z = 1 - 2 * (i + 0.5) / N_CANDIDATES
    cands.append((math.degrees(golden * i) % 360, math.degrees(math.asin(z))))
masks = np.array([clear_triangles(position(az, el)) for az, el in cands])
seen = masks[0].copy()
chosen = [0]
for _ in range(5):
    best = int(np.argmax((masks & ~seen) @ area))
    seen |= masks[best]
    chosen.append(best)
views = [{'view': k + 1, 'name': view_name(*cands[c]), 'azimuth': round(cands[c][0], 1),
          'elevation': round(cands[c][1], 1)} for k, c in enumerate(chosen)]
(SYN / 'view_coverage.json').write_text(json.dumps({
    'camera_distance': cam_dist, 'greedy_from_front': views,
    'coverage_6_views': float(area[seen].sum()), 'all_201_views': float(area[masks.any(0)].sum())}, indent=2))

# --- Materials and renders, as in step 7 --------------------------------------------------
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
        links.new(tex.outputs['Color'], next(n for n in nodes if n.type == 'BSDF_PRINCIPLED').inputs['Base Color'])
    else:
        emit = nodes.new('ShaderNodeEmission')
        links.new(tex.outputs['Color'], emit.inputs['Color'])
        links.new(emit.outputs['Emission'], next(n for n in nodes if n.type == 'OUTPUT_MATERIAL').inputs['Surface'])
    return mat


MATERIALS = {'gray': material('mv_gray')}
if TEXTURE:
    MATERIALS['lit'] = material('mv_lit', TEXTURE, lit=True)
    MATERIALS['unlit'] = material('mv_unlit', TEXTURE, lit=False)


def render(mat_key, path, transparent=False):
    me.materials.clear()
    me.materials.append(MATERIALS[mat_key])
    scene.render.film_transparent = transparent
    scene.render.image_settings.color_mode = 'RGBA' if transparent else 'RGB'
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


nv = len(verts)
coords = np.zeros((6, nv, 2), np.float32)
facing = np.zeros((6, nv), np.float32)
visible = np.zeros((6, nv), np.float32)
for k, v in enumerate(views):
    pos = position(v['azimuth'], v['elevation'])
    cam.location = pos
    cam.rotation_euler = (-pos).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()
    light.location = cam.matrix_world @ light_offset
    bpy.context.view_layer.update()
    facing[k], visible[k] = sees(pos)
    for i, p in enumerate(verts):
        c = world_to_camera_view(scene, cam, p)
        coords[k, i] = (c.x, c.y)
    n = k + 1
    render('gray', MV / 'inputs' / f'view{n}_gray.png')
    render('gray', MV / 'inputs' / f'view{n}_mask.png', transparent=True)
    if TEXTURE:
        render('lit', MV / 'standin_lit' / f'view{n}.png')
        render('unlit', MV / 'standin_unlit' / f'view{n}.png')
    print(f'view {n} ({v["name"]}): az {v["azimuth"]}, el {v["elevation"]}')
np.savez_compressed(MV / 'views_data.npz', coords=coords, facing=facing, visible=visible)
(MV / 'views.json').write_text(json.dumps(views, indent=2))
(MV / 'camera_distance.json').write_text(json.dumps(cam_dist))

# --- Triangles and the UV atlas raster, as in steps 1 and 2 -------------------------------
atlas = me.uv_layers['Atlas'].data
tri_atlas, tri_vert = [], []
for poly in me.polygons:
    loops = list(poly.loop_indices)
    for i in range(1, len(loops) - 1):
        corner = (loops[0], loops[i], loops[i + 1])
        tri_atlas.append([atlas[l].uv[:] for l in corner])
        tri_vert.append([me.loops[l].vertex_index for l in corner])
tri_atlas = np.array(tri_atlas, np.float32)
np.savez_compressed(SYN / 'mesh_data.npz', tri_atlas=tri_atlas, tri_vert=np.array(tri_vert),
                    edges=np.array([e.vertices[:] for e in me.edges]))
tri_id = np.full((N, N), -1, np.int32)
bary = np.zeros((N, N, 3), np.float32)
A = tri_atlas * [N, -N] + [0, N]          # UV -> pixel coords (row 0 = top)
for t in range(len(A)):
    (x0, y0), (x1, y1), (x2, y2) = A[t]
    det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(det) < 1e-12:
        continue
    xa, xb = int(max(math.floor(min(x0, x1, x2)), 0)), int(min(math.ceil(max(x0, x1, x2)), N))
    ya, yb = int(max(math.floor(min(y0, y1, y2)), 0)), int(min(math.ceil(max(y0, y1, y2)), N))
    px, py = np.meshgrid(np.arange(xa, xb) + 0.5, np.arange(ya, yb) + 0.5)
    w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / det
    w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / det
    w2 = 1 - w0 - w1
    inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
    ys, xs = np.nonzero(inside)
    tri_id[ya + ys, xa + xs] = t
    bary[ya + ys, xa + xs] = np.stack([w0[inside], w1[inside], w2[inside]], -1)
np.savez_compressed(SYN / 'atlas_raster.npz', tri_id=tri_id, bary=bary)

me.materials.clear()
cam.matrix_world, light.matrix_world = home                    # front camera, as in Suzanne's file
bpy.ops.wm.save_as_mainfile(filepath=str(SYN / f'{NAME}.blend'), copy=True)
print(f'STEP11 OK: {len(tri_vert)} triangles, 6 views see {area[seen].sum():.1%} clearly, '
      f'atlas covers {(tri_id >= 0).mean():.1%}')
