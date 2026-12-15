"""Step 17 (project venv): fill a texture view by view, starting from one generated front image.

The idea tested here: generate only the front view (with Gemini), then go around the model in
small steps (step 16's views). Each new view already shows part of the texture painted so far;
a "filler" predicts the unknown rest, and that is copied onto the texture before the next view.
Fillers:
  mae      - masked autoencoder (He et al. 2022), the authors' ViT-Large weights (see mae_model.py).
             It works on a 224 x 224 image cut into 16 x 16 patches: every patch that holds
             unknown surface is hidden, and the model predicts it from the visible patches. Patches of
             background are hidden too: the model takes the background as part of the picture and would
             paint it onto the model. (Background pixels in visible patches at the outline get the nearest
             known surface color.)
  mae_gan  - the same with the authors' sharper adversarial-loss weights
  mae_gradual - the 'mae' weights, filling one ring of patches at a time (those next to visible
             ones first), so every prediction has known patches right beside it
  inpaint  - Stable Diffusion 1.5 inpainting + depth ControlNet, with a text prompt as in step 12.
             A generative model: it draws one sharp possibility, not the average of all of them
  inpaint_ref - the same, with the finished front view placed to the left of the view being filled
             (and not repainted), so the model sees the whole toy while it paints
  gemini   - filled by hand in the Gemini app: the run stops at the first view that has no image
             yet and prints which two images and which prompt to give Gemini; run it again to continue
Only pixels of the model are filled; the background stays fixed, so the outline cannot drift.

Output, in <model>/<view set>/<filler>[_s<seed>]/ (view set: around, or around30 with --views):
  known{k}.png    - what the filler was given for view k (texture so far; unknown surface in gray)
  unknown{k}.png  - white where view k's surface was still unknown
  view{k}.png     - the view after filling
  gemini{k}.png   - (gemini only) Gemini's image for view k, saved there by hand
  texture.png     - the finished texture (surface no view painted stays gray)
  stats.json      - per view: the share already known; and the share of the surface painted
and <model>/<view set>/start/texture.png: the front image alone on the texture.
Spot starts from its own texture, seen from the front (step 16 with own=), so step 18 can check every
fill against the real texture.
Views that already exist are reused, so a stopped run continues; delete the folder to start over.

Run:  .venv/bin/python scripts/17_fill_view_by_view.py suzanne --fillers mae mae_gan mae_gradual
      .venv/bin/python scripts/17_fill_view_by_view.py suzanne --fillers inpaint --seeds 0 1 --rest 40
      .venv/bin/python scripts/17_fill_view_by_view.py suzanne --fillers inpaint --views around30 --rest 40
      .venv/bin/python scripts/17_fill_view_by_view.py suzanne --fillers gemini
(--rest pauses after every generated image, in seconds, so the laptop can cool down.)
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import mae_model  # noqa: E402
from texture_utils import bilinear, pad_islands  # noqa: E402


def load_step(number, name):
    spec = importlib.util.spec_from_file_location(f'step{number}', HERE / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


step12, step15 = load_step(12, '12_controlnet.py'), load_step(15, '15_paint_in_order.py')
N, PAINTED = step15.N, step15.PAINTED
START = {'suzanne': 'multiview/gemini_lines/view1.png',     # Gemini's front view (week 3, gray render + contour lines)
         'spot': 'around/inputs/view1_own.png'}             # Spot's own texture (step 16): the rest is the answer key
PHRASES = {'front': 'front view', 'front left': 'three-quarter front view', 'front right': 'three-quarter front view',
           'left side': 'side view', 'right side': 'side view', 'back left': 'three-quarter back view',
           'back right': 'three-quarter back view', 'back': 'back view',
           'top': 'top view, seen from above', 'bottom': 'bottom view, seen from below'}
GEMINI_VIEWS = {                                            # where the camera is, for Gemini (the 'gemini' filler)
    'front left': 'seen from the front left, so the face is turned toward the left edge of the image',
    'front right': 'seen from the front right, so the face is turned toward the right edge of the image',
    'left side': 'seen from the side: the face points toward the left edge of the image, the ear is in the middle '
                 'and the back of the head is on the right',
    'right side': 'seen from the side: the face points toward the right edge of the image, the ear is in the middle '
                  'and the back of the head is on the left',
    'back left': 'seen from behind and to one side: the back of the head fills most of the image, and the face is on '
                 'the far side, turned toward the left edge',
    'back right': 'seen from behind and to one side: the back of the head fills most of the image, and the face is on '
                  'the far side, turned toward the right edge',
    'back': 'seen from directly behind: the round shape is the back of the head, the two ears stick out on the left '
            'and right, and the face is on the far side',
    'top': 'seen from above: the top of the head fills the image, the ears stick out on the left and right, and the '
           'face points toward the bottom of the image',
    'bottom': 'seen from below: the underside of the head and the chin, with the face pointing toward the top of the image',
}
to8 = lambda a: (np.clip(a, 0, 1) * 255).astype(np.uint8)
load_rgb = lambda path: np.asarray(Image.open(path).convert('RGB').resize((N, N), Image.LANCZOS), np.float32) / 255


def mae_filler(kind, gradual=False):
    model = mae_model.load(kind)
    size, grid = mae_model.SIZE, mae_model.GRID

    def fill(known, unknown, inside, view, box, seed):
        x0, y0, x1, y1 = box
        shrink = lambda a, how: np.asarray(Image.fromarray(to8(a)).crop(box).resize((size, size), how), np.float32) / 255
        # The model would take the background as part of the picture and paint it onto the model, so it sees
        # none: outside the outline, the nearest known surface color (blurred, so no streaks) ...
        nearest = ndimage.distance_transform_edt(~(inside & ~unknown), return_distances=False, return_indices=True)
        around = Image.fromarray(to8(known[nearest[0], nearest[1]])).filter(ImageFilter.GaussianBlur(20))
        image = shrink(np.where(inside[..., None], known, np.asarray(around, np.float32) / 255), Image.LANCZOS)
        unknown_px = shrink(unknown, Image.BOX) > 0                       # unknown surface, at the MAE's 224 pixels
        patches = lambda px: px.reshape(grid, size // grid, grid, size // grid).any((1, 3))
        # ... and the patches with no surface in them are hidden (and never filled). Of the rest, a patch is
        # hidden if any of its pixels shows unknown surface
        outside = ~patches(shrink(inside, Image.BOX) > 0)
        hidden = patches(unknown_px)
        while hidden.any():
            pred = model.predict(image, hidden | outside)
            now = hidden
            if gradual:                                                   # only the hidden patches next to a visible one
                seen = np.pad(~(hidden | outside), 1)
                now = hidden & (seen[:-2, 1:-1] | seen[2:, 1:-1] | seen[1:-1, :-2] | seen[1:-1, 2:])
                now = now if now.any() else hidden
            take = np.kron(now, np.ones((size // grid,) * 2, bool)) & unknown_px
            image = np.where(take[..., None], pred, image)
            hidden = hidden & ~now
        new = known.copy()
        new[y0:y1, x0:x1] = np.asarray(Image.fromarray(to8(image)).resize((x1 - x0, y1 - y0), Image.BICUBIC), np.float32) / 255
        return new
    return fill


def inpaint_pipeline():
    from diffusers import (ControlNetModel, StableDiffusionControlNetInpaintPipeline, StableDiffusionPipeline,
                           UNet2DConditionModel, UniPCMultistepScheduler)
    from diffusers.utils import logging
    logging.set_verbosity_error()
    device, dtype = step12.pick_device()
    base = StableDiffusionPipeline.from_pretrained('stable-diffusion-v1-5/stable-diffusion-v1-5', torch_dtype=dtype,
                                                   variant='fp16', safety_checker=None, requires_safety_checker=False)
    # The inpainting version of Stable Diffusion 1.5: its network also gets the known pixels and the mask as input
    unet = UNet2DConditionModel.from_pretrained('stable-diffusion-v1-5/stable-diffusion-inpainting', subfolder='unet',
                                                torch_dtype=dtype, variant='fp16')
    net = ControlNetModel.from_pretrained(step12.CONTROLNETS['depth'], torch_dtype=dtype, variant='fp16')
    parts = {k: v for k, v in base.components.items() if k in ('vae', 'text_encoder', 'tokenizer', 'feature_extractor')}
    pipe = StableDiffusionControlNetInpaintPipeline(**parts, unet=unet, controlnet=net,
                                                    scheduler=UniPCMultistepScheduler.from_config(base.scheduler.config),
                                                    safety_checker=None, requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def inpaint_prompt(model, view_name, reference=False):
    phrase = PHRASES[view_name.rstrip(' 0123456789°')]                    # 'back left 120°' is a 'back left' view
    if reference:
        phrase = f'the same toy twice: front view on the left, {phrase} on the right'
    prompt = f'{step12.SUBJECTS[model]}, {phrase}, soft even lighting, plain dark gray background, ' \
             'high quality product photo'
    # After the front view, the face is already on the texture: no second one
    return prompt, step12.NEGATIVE + ('' if view_name == 'front' else ', face, eyes, mouth')


def inpaint_filler(model, folder, reference=False):
    pipe = inpaint_pipeline()
    # With a reference the image is twice as wide, so each half is smaller: 768 x 384 pixels has about as many
    # pixels as 512 x 512 (1024 x 512 needs more memory than an 18 GB laptop has)
    size = 384 if reference else step12.SIZE

    def beside(left, right):
        both = Image.new(left.mode, (2 * size, size))
        both.paste(left, (0, 0))
        both.paste(right, (size, 0))
        return both

    def fill(known, unknown, inside, view, box, seed):
        to_sd = lambda im: im.crop(box).resize((size, size), Image.LANCZOS)
        image = to_sd(Image.fromarray(to8(known)))
        repaint = to_sd(Image.fromarray((unknown * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)))
        depth = lambda k: step12.control_map(folder, k, 'depth', box).resize((size, size), Image.LANCZOS)
        control = depth(view['view'])
        prompt, negative = inpaint_prompt(model, view['name'], reference)
        if reference:
            # The finished front view goes to the left of the view being filled and is not repainted
            front = to_sd(Image.fromarray(to8(load_rgb(ROOT / model / START[model]))))
            image, repaint = beside(front, image), beside(Image.new('L', (size, size)), repaint)
            control = beside(depth(1), control)
        img = pipe(prompt, negative_prompt=negative, image=image, mask_image=repaint, control_image=control,
                   width=image.width, height=size, strength=1.0,
                   num_inference_steps=step12.STEPS, guidance_scale=step12.GUIDANCE,
                   generator=torch.Generator('cpu').manual_seed(seed * 100 + view['view'])).images[0]
        img = img.crop((img.width - size, 0, img.width, size))            # the view itself (the right half, with a reference)
        new = known.copy()
        new[box[1]:box[3], box[0]:box[2]] = np.asarray(img.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS),
                                                       np.float32) / 255
        return new
    return fill


def run(model, name, make_fill, seed=0, rest=0, view_set='around'):
    """Paints the views in order. make_fill() loads the filler; it is only called if a view is missing."""
    folder = ROOT / model / view_set
    out = folder / name
    out.mkdir(exist_ok=True)
    views = json.loads((folder / 'views.json').read_text())
    box = step12.crop_box(folder, views)
    trust, img_xy, covered = step15.per_texel_setup(model, view_set)
    front = load_rgb(ROOT / model / START[model])
    background = np.median(np.concatenate([front[0], front[-1], front[:, 0], front[:, -1]]), 0)

    tex = np.zeros((N, N, 3), np.float32)       # the texture painted so far
    weight = np.zeros((N, N), np.float32)       # how clearly each texel has been painted
    stats, fill = {'views': []}, None
    for i, v in enumerate(views):
        k = v['view']
        look = np.load(folder / 'inputs' / f'view{k}_uv.npz')
        uv, inside = look['uv'].astype(np.float32), look['inside']
        tx, ty = uv[..., 0] * N - 0.5, (1 - uv[..., 1]) * N - 0.5
        # 1. the texture so far, in this view (UV pieces extended into the gaps, so seams don't go dark)
        drawn = bilinear(pad_islands(tex, covered), tx, ty)
        painted = bilinear(pad_islands(weight[..., None], covered), tx, ty)[..., 0]
        keep = inside & (painted >= PAINTED)                              # 2. the known part
        if i == 0:
            view_img = front                                              # the front comes from the image generator
        else:
            gray = load_rgb(folder / 'inputs' / f'view{k}_gray.png')
            known = np.where(keep[..., None], drawn, np.where(inside[..., None], gray, background))
            Image.fromarray(to8(known)).save(out / f'known{k}.png')
            Image.fromarray(((inside & ~keep) * 255).astype(np.uint8)).save(out / f'unknown{k}.png')
            if (out / f'view{k}.png').exists():
                new = load_rgb(out / f'view{k}.png')                      # made earlier
            elif make_fill is None:                                       # filled by hand, with Gemini
                by_hand = sorted(out.glob(f'gemini{k}.*'))
                if not by_hand:
                    print(gemini_request(model, v, out))
                    return False
                new = load_rgb(by_hand[0])
            else:
                fill = fill or make_fill()
                new = fill(known, inside & ~keep, inside, v, box, seed)   # 3. the filler predicts the rest
                time.sleep(rest)
            soft = np.asarray(Image.fromarray((keep * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)),
                              np.float32)[..., None] / 255 * keep[..., None]
            view_img = np.where(inside[..., None], soft * drawn + (1 - soft) * new, background)
        Image.fromarray(to8(view_img)).save(out / f'view{k}.png')
        # 4. copy the new paint onto texels that weren't painted yet
        c = bilinear(view_img, img_xy[i][..., 0] * N - 0.5, (1 - img_xy[i][..., 1]) * N - 0.5)
        w = trust[i] * (weight < PAINTED)
        tex = np.where(w[..., None] > 0, (tex * weight[..., None] + c * w[..., None])
                       / np.maximum(weight + w, 1e-6)[..., None], tex)
        weight = weight + w
        stats['views'].append({'view': k, 'name': v['name'], 'known': float(keep.sum() / inside.sum()),
                               'surface_painted': float((weight >= PAINTED)[covered].mean())})
        if i == 0:
            (folder / 'start').mkdir(exist_ok=True)
            save_texture(tex, weight, covered, folder / 'start' / 'texture.png')
    save_texture(tex, weight, covered, out / 'texture.png')
    (out / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(f'{model} {name}: known share per view ' + ' '.join(f'{s["known"]:.0%}' for s in stats['views'][1:])
          + f'; surface painted {stats["views"][-1]["surface_painted"]:.0%}', flush=True)
    return True


def gemini_request(model, view, out):
    seen = GEMINI_VIEWS[view['name'].rstrip(' 0123456789°')]
    k = view['view']
    return f'''{model} {out.name}: stopped at view {k} ({view['name']}). To continue:
  1. Open a new Gemini chat and attach two images, in this order:
       {model}/{START[model]}   (the finished front view)
       {(out / f'known{k}.png').relative_to(ROOT)}   (the view to fill in)
  2. Paste this prompt:

The first image is a finished plush toy monkey head, seen from the front. The second image is a 3D render of the same toy head, {seen}. It is only partly painted: the plain gray areas have no texture yet. Paint the gray areas so that the second image shows the same toy as the first image, with the same fur colors and material, continuing the painted parts without a visible border. The eyes, nose and mouth are already painted or hidden, so do not draw new ones. Do not change the parts that are already painted. Keep the exact same shape, outline, position, camera angle and image size. Don't change the background.

  3. Save Gemini's image as {(out / f'gemini{k}.png').relative_to(ROOT)} and run this command again.'''


def save_texture(tex, weight, covered, path):
    shown = np.where((weight > 0)[..., None], tex, 0.5)                   # unpainted surface: plain gray
    Image.fromarray(to8(pad_islands(shown, covered))).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--fillers', nargs='+', default=['mae', 'mae_gan', 'mae_gradual'],
                    choices=['mae', 'mae_gan', 'mae_gradual', 'inpaint', 'inpaint_ref', 'gemini'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0], help='for inpaint (the MAE has no randomness)')
    ap.add_argument('--rest', type=float, default=0, help='seconds to pause after each generated image (cooling)')
    ap.add_argument('--views', default='around', help="step 16's view set: around (45-degree steps) or around30")
    a = ap.parse_args()
    for filler in a.fillers:
        if filler in ('inpaint', 'inpaint_ref'):
            loaded = []                                                  # loaded once, shared by the seeds

            def make():
                if not loaded:
                    loaded.append(inpaint_filler(a.model, ROOT / a.model / a.views, filler == 'inpaint_ref'))
                return loaded[0]
            for seed in a.seeds:
                run(a.model, f'{filler}_s{seed}', make, seed, a.rest, a.views)
        elif filler == 'gemini':
            run(a.model, 'gemini', None, view_set=a.views)
        else:
            run(a.model, filler, lambda: mae_filler('gan' if filler == 'mae_gan' else 'pixel', filler == 'mae_gradual'),
                view_set=a.views)
    print('STEP17 OK')


if __name__ == '__main__':
    main()
