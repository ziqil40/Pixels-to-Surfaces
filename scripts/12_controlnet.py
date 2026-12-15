"""Step 12 (project venv): texture each view with Stable Diffusion 1.5 + ControlNet.

ControlNet (Zhang, Rao & Agrawala 2023) adds a second input to Stable Diffusion: a map of the
shape (depth, surface normals, a line drawing, edges). The generated image is trained to follow
that map, so the texture should land on the model's real shape instead of a redrawn one.

For each view of a model (from steps 7/11 and 10), generates one image per control type and seed:
  gray    - no ControlNet: image-to-image from the gray render (closest to how Gemini was used)
  depth   - depth map (ControlNet v1.1 depth)
  normal  - normal map (ControlNet v1.1 normalbae), in the colors that model was trained on:
            red = facing left, green = up, blue = toward the camera
  lines   - occluding + suggestive contours from step 10 (ControlNet v1.1 lineart)
  canny   - edges found in the gray render by the Canny detector, as in the paper's Figure 1
            (ControlNet v1.1 canny); unlike "lines", these include shading and shadow edges
  depth+lines - both maps at once (the paper's "multiple conditions")
Images go to <model>/multiview/sd_<control>_s<seed>/view{k}.png, at the same size and position
as the gray input, so steps 8 and 9 can score them like Gemini's. The maps given to ControlNet
are saved in <model>/multiview/sd_maps/.

Images that already exist are skipped, so a stopped run can simply be started again. --rest pauses
after every image (in seconds) so the GPU and the laptop can cool down between images.

Run:  .venv/bin/python scripts/12_controlnet.py suzanne --controls gray depth normal lines canny --seeds 0 1 2 --rest 40
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
SIZE = 512                      # Stable Diffusion 1.5's native resolution
STEPS, GUIDANCE, IMG2IMG_STRENGTH = 25, 7.5, 0.75
SUBJECTS = {
    'suzanne': 'a plush toy monkey head with brown fur and a cream-colored face',
    'spot': 'a cute toy cow, white with black spots, pink nose and brown horns',
}
CONTROLNETS = {
    'depth': 'lllyasviel/control_v11f1p_sd15_depth',
    'normal': 'lllyasviel/control_v11p_sd15_normalbae',
    'lines': 'lllyasviel/control_v11p_sd15_lineart',
    'canny': 'lllyasviel/control_v11p_sd15_canny',
}
NEGATIVE = 'text, watermark, lowres, blurry, deformed, extra heads, extra limbs, cropped, room, floor, furniture'


def pick_device():
    # The computer's graphics chip: NVIDIA (cuda) on the Windows laptop, Apple (mps) on the Mac.
    # Without either it falls back to the processor, which is very slow and needs 32-bit numbers.
    if torch.cuda.is_available():
        return 'cuda', torch.float16
    if torch.backends.mps.is_available():
        return 'mps', torch.float16
    return 'cpu', torch.float32


def view_prompt(subject, name):
    # View-dependent prompt, as in TEXTure / Text2Tex: say which side the camera sees
    side = {'front': 'front view', 'top': 'top view, seen from above', 'bottom': 'bottom view, seen from below'}
    phrase = side.get(name) or name.replace('left side', 'side view').replace('right side', 'side view') \
        .replace('back', 'back view').replace(', from', ', seen from')
    prompt = f'{subject}, {phrase}, soft even lighting, plain dark gray background, high quality product photo'
    negative = NEGATIVE + (', face, eyes, mouth' if 'back' in name else '')
    return prompt, negative


def crop_box(mv, views):
    # One square crop that holds the model in every view, with a margin
    masks = [np.asarray(Image.open(mv / 'inputs' / f'view{v["view"]}_mask.png'))[..., 3] > 127 for v in views]
    ys, xs = np.nonzero(np.any(masks, 0))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 * 1.08
    half = min(half, cx, cy, 1024 - cx, 1024 - cy)
    return tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))


def control_map(mv, k, control, box):
    inp = mv / 'inputs'
    load = lambda name: Image.open(inp / f'view{k}_{name}.png').convert('RGB').crop(box).resize((SIZE, SIZE), Image.LANCZOS)
    if control == 'gray' or control == 'depth':
        return load(control)
    if control == 'normal':
        n = np.asarray(load('normal')).astype(np.float32)
        inside = np.asarray(Image.open(inp / f'view{k}_mask.png').crop(box).resize((SIZE, SIZE)))[..., 3] > 127
        n[..., 0] = 255 - n[..., 0]                               # x flipped: red = facing left
        n = np.where(inside[..., None], n, [128, 128, 255])         # background: a wall facing the camera
        return Image.fromarray(n.astype(np.uint8))
    if control == 'lines':
        return Image.fromarray(255 - np.asarray(load('lines')))     # white lines on black, as lineart expects
    if control == 'canny':
        import cv2
        edges = cv2.Canny(np.asarray(load('gray').convert('L')), 50, 100)
        return Image.fromarray(edges).convert('RGB')
    raise ValueError(control)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--controls', nargs='+', default=['gray', 'depth', 'normal', 'lines', 'canny'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--views', nargs='+', type=int)
    ap.add_argument('--rest', type=float, default=0, help='seconds to pause after each image (cooling)')
    a = ap.parse_args()

    from diffusers import (ControlNetModel, StableDiffusionControlNetPipeline, StableDiffusionImg2ImgPipeline,
                           UniPCMultistepScheduler)
    from diffusers.utils import logging
    logging.set_verbosity_error()
    device, dtype = pick_device()
    mv = ROOT / a.model / 'multiview'
    views = json.loads((mv / 'views.json').read_text())
    if a.views:
        views = [v for v in views if v['view'] in a.views]
    box = crop_box(mv, json.loads((mv / 'views.json').read_text()))
    (mv / 'sd_maps').mkdir(exist_ok=True)

    base = StableDiffusionImg2ImgPipeline.from_pretrained(
        'stable-diffusion-v1-5/stable-diffusion-v1-5', torch_dtype=dtype, variant='fp16',
        safety_checker=None, requires_safety_checker=False)
    base.scheduler = UniPCMultistepScheduler.from_config(base.scheduler.config)
    base.set_progress_bar_config(disable=True)
    parts = {k: v for k, v in base.components.items() if k in
             ('vae', 'text_encoder', 'tokenizer', 'unet', 'scheduler', 'feature_extractor')}
    cache = {}
    for control in a.controls:
        names = control.split('+')
        if control == 'gray':
            pipe = base.to(device)
        else:
            for nm in names:
                if nm not in cache:
                    cache[nm] = ControlNetModel.from_pretrained(CONTROLNETS[nm], torch_dtype=dtype, variant='fp16')
            nets = [cache[nm] for nm in names]
            pipe = StableDiffusionControlNetPipeline(**parts, controlnet=nets if len(nets) > 1 else nets[0],
                                                     safety_checker=None, requires_safety_checker=False).to(device)
            pipe.set_progress_bar_config(disable=True)
        for seed in a.seeds:
            out = mv / f'sd_{control}_s{seed}'
            out.mkdir(exist_ok=True)
            t0 = time.time()
            for v in views:
                k = v['view']
                if (out / f'view{k}.png').exists():
                    continue
                maps = [control_map(mv, k, nm, box) for nm in names]
                for nm, m in zip(names, maps):
                    m.save(mv / 'sd_maps' / f'view{k}_{nm}.png')
                prompt, negative = view_prompt(SUBJECTS[a.model], v['name'])
                gen = torch.Generator('cpu').manual_seed(seed * 100 + k)
                if control == 'gray':
                    img = pipe(prompt, image=maps[0], strength=IMG2IMG_STRENGTH, negative_prompt=negative,
                               num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=gen).images[0]
                else:
                    img = pipe(prompt, image=maps if len(maps) > 1 else maps[0], negative_prompt=negative,
                               num_inference_steps=STEPS, guidance_scale=GUIDANCE, generator=gen).images[0]
                # Back to the gray input's frame: same size and position, background color around it
                rgb = np.asarray(img)
                border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
                canvas = Image.new('RGB', (1024, 1024), tuple(int(c) for c in np.median(border, 0)))
                canvas.paste(img.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS), box[:2])
                canvas.save(out / f'view{k}.png')
                time.sleep(a.rest)
            print(f'{a.model} {control} seed {seed}: {len(views)} views in {time.time() - t0:.0f}s', flush=True)
    print('STEP12 OK')


if __name__ == '__main__':
    main()
