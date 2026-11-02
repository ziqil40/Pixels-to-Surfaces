"""Step 3 (runs inside Blender).

Renders Suzanne with each texture version from the same 4 angles as the manual renders:
  untextured  - the original model, plain gray, no texture
  projection  - Gemini's image projected from the front camera (what you built by hand)
  coverage    - green = camera saw it clearly, red = camera saw it badly or not at all
  v1_single   - projection where it's trustworthy + brown quilted fur everywhere else
  v2_guided   - same, but unseen spots copy the fur type (brown/cream) of the nearest seen spot
  v3_surface  - same, but the brown/cream choice spreads along the mesh surface
  v3_course   - v3 with the fur synthesized by Ziqi's course quilting code
  zebra_*     - Gemini's zebra texture: projection only, and with quilted stripes (course code)
  uv_pieces   - each point colored by its position in the flattened UV layout (shows the seams)
  mv_*        - 6-view experiment: how many views see each spot, where the views disagree,
                and all views combined into one texture

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b suzanne/synthesis/suzanne_synthesis.blend \
      --python scripts/3_render_comparison.py
"""
import math
from pathlib import Path

import bpy

OUT = Path(bpy.data.filepath).parent
SUZ = OUT.parent
RENDERS = OUT / 'renders'
RENDERS.mkdir(exist_ok=True)
ANGLES = [0, 45, 90, 180]
VARIANTS = {
    'untextured': (None, None),
    'projection': (SUZ / 'suzanne_gemini.png', 'UVMap'),
    'coverage': (OUT / 'texture_coverage.png', 'Atlas'),
    'v1_single': (OUT / 'texture_v1_single.png', 'Atlas'),
    'v2_guided': (OUT / 'texture_v2_guided.png', 'Atlas'),
    'v3_surface': (OUT / 'texture_v3_surface.png', 'Atlas'),
    'v3_course': (OUT / 'texture_v3_course.png', 'Atlas'),
    'zebra_projection': (SUZ / 'zebra.jpeg', 'UVMap'),
    'zebra_course': (OUT / 'texture_zebra_course.png', 'Atlas'),
    'uv_pieces': (OUT / 'texture_uv_pieces.png', 'Atlas'),
}
# 6-view experiment (steps 7-8): render whatever textures exist so far
MV = SUZ / 'multiview'
if (MV / 'coverage' / 'overlap_texture.png').exists():
    VARIANTS['mv_overlap'] = (MV / 'coverage' / 'overlap_texture.png', 'Atlas')
for tex in sorted((MV / 'results').glob('*/*_texture.png')):
    VARIANTS[f'mv_{tex.parent.name}_{tex.stem.removesuffix("_texture")}'] = (tex, 'Atlas')

obj = bpy.data.objects['Suzanne']
scene = bpy.context.scene


def make_material(name, image_path, uv_name):
    # Principled BSDF whose Base Color reads an image through a specific UV map
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):   # Blender 5+ materials always use nodes
        mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    if image_path is None:      # no texture: Blender's default plain gray, like the gray input render
        return mat
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(image_path), check_existing=True)
    uv = nodes.new('ShaderNodeUVMap')
    uv.uv_map = uv_name
    links.new(uv.outputs['UV'], tex.inputs['Vector'])
    links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    return mat


for variant, (image_path, uv_name) in VARIANTS.items():
    obj.data.materials.clear()
    obj.data.materials.append(make_material(variant, image_path, uv_name))
    for angle in ANGLES:
        obj.rotation_euler.z = math.radians(angle)
        scene.render.filepath = str(RENDERS / f'{variant}_{angle:03d}.png')
        bpy.ops.render.render(write_still=True)
    print('rendered', variant)

# Save the file showing the final result, so you can open it and look around
obj.rotation_euler.z = 0
obj.data.materials.clear()
obj.data.materials.append(bpy.data.materials['v3_surface'])
bpy.ops.wm.save_mainfile()
print('STEP3 OK')
