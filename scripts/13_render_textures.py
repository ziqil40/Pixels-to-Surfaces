"""Step 13 (runs inside Blender): render a model with each combined texture, at 5 angles.

Like step 3, but for any model: the model turns in front of the fixed front camera (0, 45, 90,
180 and 270 degrees; 90 shows the right side, 270 the left side). Renders, into <model>/synthesis/renders/:
  untextured_<angle>.png             - plain gray
  own_texture_<angle>.png            - the model's own texture, if it has one (Spot does)
  mv_<folder>_combined_<angle>.png   - the 6 views blended into one texture by step 8, for every
                                       folder in <model>/multiview/results/
  around_<folder>_<angle>.png        - step 17's textures, filled view by view, for every folder
                                       in <model>/around/ (around30_<folder> for <model>/around30/)

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b spot/synthesis/spot.blend \
      --python scripts/13_render_textures.py -- spot Spot spot/download/spot/spot_texture.png
Arguments: model folder, object name, the model's own texture (optional). Add only=<start> to render
just the textures whose name starts that way (for example only=around).
"""
import math
import sys
from pathlib import Path

import bpy

ROOT = Path(bpy.data.filepath).resolve().parent.parent.parent
args = sys.argv[sys.argv.index('--') + 1:]
ONLY = next((a[5:] for a in args if a.startswith('only=')), '')
args = [a for a in args if not a.startswith('only=')]
MODEL, OBJ = args[0], args[1]
OWN = ROOT / args[2] if len(args) > 2 else None
RENDERS = ROOT / MODEL / 'synthesis' / 'renders'
RENDERS.mkdir(parents=True, exist_ok=True)
ANGLES = [0, 45, 90, 180, 270]

scene = bpy.context.scene
obj = bpy.data.objects[OBJ]
textures = {'untextured': None}
if OWN:
    textures['own_texture'] = OWN
for tex in sorted((ROOT / MODEL / 'multiview' / 'results').glob('*/combined_texture.png')):
    textures[f'mv_{tex.parent.name}_combined'] = tex
for tex in sorted((ROOT / MODEL).glob('around*/*/texture.png')):
    textures[f'{tex.parent.parent.name}_{tex.parent.name}'] = tex


def material(name, image):
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    if image is None:
        return mat
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(image), check_existing=True)
    uv = nodes.new('ShaderNodeUVMap')
    uv.uv_map = 'Atlas'
    links.new(uv.outputs['UV'], tex.inputs['Vector'])
    links.new(tex.outputs['Color'], next(n for n in nodes if n.type == 'BSDF_PRINCIPLED').inputs['Base Color'])
    return mat


scene.render.film_transparent = False
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
textures = {name: image for name, image in textures.items() if name.startswith(ONLY)}
for name, image in textures.items():
    obj.data.materials.clear()
    obj.data.materials.append(material(name, image))
    for angle in ANGLES:
        obj.rotation_euler.z = math.radians(angle)
        scene.render.filepath = str(RENDERS / f'{name}_{angle:03d}.png')
        bpy.ops.render.render(write_still=True)
obj.rotation_euler.z = 0
print(f'STEP13 OK: {len(textures)} textures x {len(ANGLES)} angles')
