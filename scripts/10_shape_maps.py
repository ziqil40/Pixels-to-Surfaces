"""Step 10 (runs inside Blender): shape maps for each view, to guide image generators.

From the same cameras as the gray inputs (<multiview>/views.json), renders into inputs/:
  view{k}_lines.png         - line drawing: black lines on white. Occluding contours (where the
                              surface turns away from the camera, including the outline) plus
                              suggestive contours (DeCarlo et al. 2003): lines where the surface
                              *almost* turns away, such as the eye sockets and the brow. Drawn by
                              Blender's Freestyle, which implements that paper.
  view{k}_outline_only.png  - the same without suggestive contours, for comparison
  view{k}_gray_lines.png    - the gray input with the lines drawn on top
  view{k}_depth.png         - depth map in the style ControlNet was trained on (from the MiDaS
                              depth estimator): near = white, far = darker, background = black
  view{k}_normal.png        - which way the surface faces, as seen by the camera: red = right,
                              green = up, blue = toward the camera (step 11 converts it to the
                              color convention its ControlNet expects)
  view{k}_uv.npz            - for every pixel, the point of the UV layout (texture) it shows, and
                              whether the model covers it (used by step 15 to paint view by view)

Run (Suzanne):
  /Applications/Blender.app/Contents/MacOS/Blender -b suzanne/synthesis/suzanne_synthesis.blend \
      --python scripts/10_shape_maps.py
For another model, pass its multiview folder and object name after "--". Add "uv-only" after
them to render only the UV lookups.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
MV = Path(args[0]) if args else Path(bpy.data.filepath).parent.parent / 'multiview'
OBJ = args[1] if len(args) > 1 else 'Suzanne'
UV_ONLY = 'uv-only' in args
LINE_PX = 2.5                        # line width in a 1024 x 1024 image

scene = bpy.context.scene
obj = bpy.data.objects[OBJ]
cam = bpy.data.objects['Camera']
obj.rotation_euler = (0, 0, 0)
SMOOTHING = scene.render.filter_size, scene.eevee.taa_render_samples   # the scene's own settings
views = json.loads((MV / 'views.json').read_text())
dist = json.loads((MV / 'camera_distance.json').read_text()) if (MV / 'camera_distance.json').exists() \
    else json.loads((MV.parent / 'synthesis' / 'view_coverage.json').read_text())['camera_distance']


def place_camera(az_deg, el_deg):
    # Exactly as in step 7: on a sphere around the origin, pointing at it
    az, el = math.radians(az_deg), math.radians(el_deg)
    pos = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * dist
    cam.location = pos
    cam.rotation_euler = (-pos).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.view_layer.update()


def emission_material(name, make_color):
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    for n in [n for n in nodes if n.type != 'OUTPUT_MATERIAL']:
        nodes.remove(n)
    out = next(n for n in nodes if n.type == 'OUTPUT_MATERIAL')   # look up after removing: old handles go stale
    emit = nodes.new('ShaderNodeEmission')
    links.new(make_color(nodes, links), emit.inputs['Color'])
    links.new(emit.outputs['Emission'], out.inputs['Surface'])
    return mat


def depth_color(nodes, links):
    camdata = nodes.new('ShaderNodeCameraData')
    scale = nodes.new('ShaderNodeMath'); scale.operation = 'DIVIDE'; scale.inputs[1].default_value = 2 * dist
    links.new(camdata.outputs['View Distance'], scale.inputs[0])
    gray = nodes.new('ShaderNodeCombineXYZ')
    for i in range(3):
        links.new(scale.outputs[0], gray.inputs[i])
    return gray.outputs[0]


def normal_color(nodes, links):
    geo = nodes.new('ShaderNodeNewGeometry')
    half = nodes.new('ShaderNodeVectorMath'); half.operation = 'MULTIPLY_ADD'
    half.inputs[1].default_value = (0.5, 0.5, 0.5); half.inputs[2].default_value = (0.5, 0.5, 0.5)
    links.new(geo.outputs['Normal'], half.inputs[0])
    return half.outputs[0]


def uv_color(nodes, links):
    uv = nodes.new('ShaderNodeUVMap')
    uv.uv_map = 'Atlas'
    return uv.outputs['UV']


def white(nodes, links):
    rgb = nodes.new('ShaderNodeRGB'); rgb.outputs[0].default_value = (1, 1, 1, 1)
    return rgb.outputs[0]


MATS = {'depth': emission_material('map_depth', depth_color),
        'normal': emission_material('map_normal', normal_color),
        'white': emission_material('map_white', white),
        'uv': emission_material('map_uv', uv_color)}


def setup_lines(suggestive):
    fs = bpy.context.view_layer.freestyle_settings
    fs.mode = 'EDITOR'
    fs.use_smoothness = True               # follow the smooth surface, not the flat polygons
    fs.use_culling = False
    fs.use_suggestive_contours = suggestive
    fs.kr_derivative_epsilon = 0.05        # drop the weakest suggestive contours (0.3 removed them all)
    fs.sphere_radius = 1.0                 # curvature measured over a small neighborhood (3 lost the nose)
    while fs.linesets:
        fs.linesets.remove(fs.linesets[0])
    ls = fs.linesets.new('lines')
    ls.select_by_visibility = True
    ls.visibility = 'VISIBLE'
    ls.select_by_edge_types = True
    for t in ['border', 'crease', 'ridge_valley', 'material_boundary', 'edge_mark']:
        setattr(ls, f'select_{t}', False)
    ls.select_silhouette = ls.select_contour = ls.select_external_contour = True
    ls.select_suggestive_contour = suggestive
    ls.linestyle.color = (0, 0, 0)
    ls.linestyle.thickness = LINE_PX
    ls.linestyle.use_length_min = True     # drop dashes shorter than 15 px: curvature noise, not shape
    ls.linestyle.length_min = 15


def set_background(color):
    world = scene.world or bpy.data.worlds.new('World')
    scene.world = world
    if bpy.app.version < (5, 0, 0):
        world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == 'BACKGROUND')
    old = tuple(bg.inputs['Color'].default_value), bg.inputs['Strength'].default_value
    bg.inputs['Color'].default_value, bg.inputs['Strength'].default_value = color
    return old


def render(mat, path, *, raw=False, lines=None):
    # raw: exact values (no color management, 32-bit float EXR) with a transparent background
    obj.data.materials.clear()
    obj.data.materials.append(MATS[mat])
    scene.render.film_transparent = raw
    scene.view_settings.view_transform = 'Raw' if raw else 'Standard'
    scene.view_settings.look = 'None'
    scene.render.image_settings.file_format = 'OPEN_EXR' if raw else 'PNG'
    scene.render.image_settings.color_mode = 'RGBA' if raw else 'RGB'
    scene.render.image_settings.color_depth = '32' if raw else '8'
    scene.render.use_freestyle = lines is not None
    scene.render.line_thickness_mode = 'ABSOLUTE'
    # No edge smoothing for the UV lookup: averaging pixels across a UV seam would mix two
    # unrelated points of the texture
    scene.render.filter_size = 0.0 if mat == 'uv' else SMOOTHING[0]
    scene.eevee.taa_render_samples = 1 if mat == 'uv' else SMOOTHING[1]
    if lines is not None:
        setup_lines(lines)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def read_image(path):
    # Pixel values as an array, top row first (Blender stores images bottom row first)
    img = bpy.data.images.load(str(path))
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1]


def save_png(rgb, path):
    h, w = rgb.shape[:2]
    img = bpy.data.images.new('out', w, h, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    rgba = np.concatenate([np.clip(rgb, 0, 1), np.ones((h, w, 1))], 2)[::-1]
    img.pixels.foreach_set(rgba.astype(np.float32).ravel())
    img.filepath_raw = str(path)
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


for p in obj.data.polygons:                   # smooth normals, as in the gray render
    p.use_smooth = True
tmp = MV / 'inputs' / '_tmp.exr'
for v in views:
    k = v['view']
    place_camera(v['azimuth'], v['elevation'])
    inp = MV / 'inputs'

    render('uv', tmp, raw=True)
    px = read_image(tmp)
    uv = px[..., :2] / np.maximum(px[..., 3:], 1e-6)
    np.savez_compressed(inp / f'view{k}_uv.npz', uv=uv.astype(np.float16), inside=px[..., 3] > 0.99)
    if UV_ONLY:
        continue

    render('depth', tmp, raw=True)
    px = read_image(tmp)
    alpha = px[..., 3]
    inside = alpha > 0.5
    dist_px = px[..., 0] / np.maximum(alpha, 1e-6) * 2 * dist       # EXR colors are premultiplied by alpha
    inv = np.where(inside, 1 / np.maximum(dist_px, 1e-6), 0)
    lo, hi = inv[inside].min(), inv[inside].max()
    depth = np.where(inside, 0.2 + 0.8 * (inv - lo) / (hi - lo), 0) * np.clip(alpha, 0, 1)
    save_png(np.repeat(depth[..., None], 3, 2), inp / f'view{k}_depth.png')

    render('normal', tmp, raw=True)
    px = read_image(tmp)
    n_world = px[..., :3] / np.maximum(px[..., 3:], 1e-6) * 2 - 1
    rot = np.array(cam.matrix_world.to_3x3())                         # columns: camera right, up, backward
    n_cam = np.stack([n_world @ rot[:, i] for i in range(3)], -1)      # small "@": 3 numbers per pixel
    n_cam /= np.maximum(np.linalg.norm(n_cam, axis=-1, keepdims=True), 1e-6)
    save_png(np.where(inside[..., None], n_cam * 0.5 + 0.5, 0), inp / f'view{k}_normal.png')

    old = set_background(((1, 1, 1, 1), 1.0))   # white model on white: only the lines show
    render('white', inp / f'view{k}_lines.png', lines=True)
    render('white', inp / f'view{k}_outline_only.png', lines=False)
    set_background(old)
    gray = read_image(inp / f'view{k}_gray.png')[..., :3]
    lines = read_image(inp / f'view{k}_lines.png')[..., :3]
    save_png(gray * lines, inp / f'view{k}_gray_lines.png')
    print(f'view {k}: maps saved')
tmp.unlink(missing_ok=True)
print('STEP10 OK')
