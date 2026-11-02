"""Step 5 (runs inside Blender): how many camera views does it take to see Suzanne clearly?

No Gemini needed: this is pure geometry. For each camera position (same distance as your
camera, always pointing at Suzanne), it marks which parts of the surface that view sees
"clearly" (facing within 60 degrees of the camera, with nothing blocking the view), then
compares two ways of choosing views:
  ring    - n cameras evenly spaced around her at eye level, starting from the front
  greedy  - start from the front, then repeatedly add whichever of 200 candidate positions
            (spread evenly over a sphere) adds the most not-yet-seen surface
Results go to synthesis/view_coverage.json.

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b suzanne/synthesis/suzanne_synthesis.blend \
      --python scripts/5_view_coverage.py
"""
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

OUT = Path(bpy.data.filepath).parent
CLEAR_COS = 0.5          # within 60 degrees of head-on, same threshold as step 2
N_CANDIDATES = 200
MAX_VIEWS = 10

obj = bpy.data.objects['Suzanne']
obj.rotation_euler = (0, 0, 0)
bpy.context.view_layer.update()
cam_dist = bpy.data.objects['Camera'].matrix_world.translation.length
me = obj.data
mw = obj.matrix_world
normal_mat = mw.to_3x3().inverted().transposed()
verts = [mw @ v.co for v in me.vertices]
vnorm = [(normal_mat @ v.normal).normalized() for v in me.vertices]
V = np.array([v[:] for v in verts]); NRM = np.array([n[:] for n in vnorm])
bvh = BVHTree.FromPolygons(verts, [p.vertices[:] for p in me.polygons])
tris = np.array([(p.vertices[0], p.vertices[i], p.vertices[i + 1])
                 for p in me.polygons for i in range(1, len(p.vertices) - 1)])
P = V[tris]
area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
area /= area.sum()


def position(az_deg, el_deg):
    # az 0 = front (your camera), 90 = her side, 180 = back; el 90 = straight above
    az, el = math.radians(az_deg), math.radians(el_deg)
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * cam_dist


def clear_triangles(cam):
    c = np.array(cam[:])
    to_cam = c - V
    facing = (NRM * to_cam).sum(1) / np.linalg.norm(to_cam, axis=1)
    visible = np.zeros(len(V))
    for i in np.flatnonzero(facing > 0.2):
        target = verts[i] + vnorm[i] * 1e-3
        direction = target - cam
        dist = direction.length
        hit, _, _, hit_dist = bvh.ray_cast(cam, direction.normalized(), dist)
        visible[i] = hit is None or hit_dist >= dist - 2e-3
    return (facing[tris].mean(1) > CLEAR_COS) & (visible[tris].mean(1) > 0.5)


def coverage(mask):
    return float(area[mask].sum())


# Ring of n views at eye level
ring = {}
for n in range(1, MAX_VIEWS + 1):
    seen = np.zeros(len(tris), bool)
    for k in range(n):
        seen |= clear_triangles(position(360 * k / n, 0))
    ring[n] = coverage(seen)

# Candidate positions spread evenly over a sphere (Fibonacci lattice), plus the front view
golden = math.pi * (3 - math.sqrt(5))
cands = [(0.0, 0.0)]
for i in range(N_CANDIDATES):
    z = 1 - 2 * (i + 0.5) / N_CANDIDATES
    cands.append(((math.degrees(golden * i) % 360), math.degrees(math.asin(z))))
masks = np.array([clear_triangles(position(az, el)) for az, el in cands])

seen = masks[0].copy()
greedy = [{'azimuth': 0.0, 'elevation': 0.0, 'coverage': coverage(seen)}]
for _ in range(MAX_VIEWS - 1):
    gains = (masks & ~seen) @ area
    best = int(np.argmax(gains))
    seen |= masks[best]
    az, el = cands[best]
    greedy.append({'azimuth': round(az, 1), 'elevation': round(el, 1), 'coverage': coverage(seen)})

result = {
    'clear_threshold_deg': 60,
    'camera_distance': cam_dist,
    'ring_eye_level': ring,
    'greedy_from_front': greedy,
    'all_201_views': coverage(masks.any(0)),
}
(OUT / 'view_coverage.json').write_text(json.dumps(result, indent=2))
print('STEP5 OK', json.dumps({'ring': {k: round(v, 3) for k, v in ring.items()},
                              'greedy': [round(g['coverage'], 3) for g in greedy],
                              'all': round(result['all_201_views'], 3)}))
