"""Step 15 (project venv): paint the views one after another, so they agree.

Step 12 paints every view on its own, so each view invents its own toy. Here the views are painted
in order, front first, as in TEXTure (Richardson et al. 2023) and Text2Tex (Chen et al. 2023):
  1. the texture painted so far is drawn into the next view (using step 10's per-pixel UV lookup)
  2. pixels whose surface an earlier view already painted clearly are kept as they are
  3. Stable Diffusion + depth ControlNet paints only the rest (inpainting), with step 12's prompt
  4. the new paint is copied onto the texture, only where nothing was painted yet
Output: <model>/multiview/sd_inorder_s<seed>/view{k}.png, scored by steps 8 and 14 like the others.

Run:  .venv/bin/python scripts/15_paint_in_order.py suzanne --seeds 0 1 2 --rest 40
(--rest pauses after every image, in seconds, so the laptop can cool down.)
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from texture_utils import bilinear, pad_islands  # noqa: E402

spec = importlib.util.spec_from_file_location('step12', HERE / '12_controlnet.py')
step12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step12)

N = 1024
KEEP_FULL, KEEP_NONE = 0.60, 0.35          # same trust ramp as steps 2 and 8 (53-70 degrees)
PAINTED = 0.5                               # a texel counts as painted once its trust reaches this


def per_texel_setup(model, folder='multiview'):
    # folder: the set of views to use ('multiview' = the 6 views; 'around' = step 16's small steps)
    syn, mv = ROOT / model / 'synthesis', ROOT / model / folder
    raster = np.load(syn / 'atlas_raster.npz')
    tri_id, bary = raster['tri_id'], raster['bary']
    covered = tri_id >= 0
    tid = np.where(covered, tri_id, 0)
    tri_vert = np.load(syn / 'mesh_data.npz')['tri_vert']
    vd = np.load(mv / 'views_data.npz')

    def per_texel(v):
        v = v[tri_vert][tid]
        return (v * bary).sum(2) if v.ndim == 3 else (v * bary[..., None]).sum(2)

    trust = [np.clip((per_texel(vd['facing'][k]) - KEEP_NONE) / (KEEP_FULL - KEEP_NONE), 0, 1)
             * np.clip(per_texel(vd['visible'][k]), 0, 1) * covered for k in range(len(vd['facing']))]
    img_xy = [per_texel(vd['coords'][k]) for k in range(len(vd['facing']))]
    return trust, img_xy, covered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--rest', type=float, default=0, help='seconds to pause after each image (cooling)')
    a = ap.parse_args()

    from diffusers import (ControlNetModel, StableDiffusionControlNetInpaintPipeline, StableDiffusionPipeline,
                           UniPCMultistepScheduler)
    from diffusers.utils import logging
    logging.set_verbosity_error()
    device, dtype = step12.pick_device()
    mv = ROOT / a.model / 'multiview'
    views = json.loads((mv / 'views.json').read_text())
    box = step12.crop_box(mv, views)
    bw, bh = box[2] - box[0], box[3] - box[1]
    trust, img_xy, covered = per_texel_setup(a.model)

    base = StableDiffusionPipeline.from_pretrained('stable-diffusion-v1-5/stable-diffusion-v1-5', torch_dtype=dtype,
                                                   variant='fp16', safety_checker=None, requires_safety_checker=False)
    net = ControlNetModel.from_pretrained(step12.CONTROLNETS['depth'], torch_dtype=dtype, variant='fp16')
    parts = {k: v for k, v in base.components.items() if k in ('vae', 'text_encoder', 'tokenizer', 'unet', 'feature_extractor')}
    pipe = StableDiffusionControlNetInpaintPipeline(**parts, scheduler=UniPCMultistepScheduler.from_config(base.scheduler.config),
                                                    controlnet=net, safety_checker=None,
                                                    requires_safety_checker=False).to(device)
    pipe.set_progress_bar_config(disable=True)

    for seed in a.seeds:
        out = mv / f'sd_inorder_s{seed}'
        out.mkdir(exist_ok=True)
        tex = np.zeros((N, N, 3), np.float32)       # the texture painted so far
        weight = np.zeros((N, N), np.float32)       # how clearly each texel has been painted
        t0 = time.time()
        for i, v in enumerate(views):
            k = v['view']
            look = np.load(mv / 'inputs' / f'view{k}_uv.npz')
            uv, inside = look['uv'].astype(np.float32), look['inside']
            tx, ty = uv[..., 0] * N - 0.5, (1 - uv[..., 1]) * N - 0.5
            # 1. the texture so far, in this view (UV pieces extended into the gaps, so seams don't go dark)
            drawn = bilinear(pad_islands(tex, covered), tx, ty)
            painted = bilinear(pad_islands(weight[..., None], covered), tx, ty)[..., 0]
            keep = inside & (painted >= PAINTED)                             # 2. already painted clearly
            gray = np.asarray(Image.open(mv / 'inputs' / f'view{k}_gray.png').convert('RGB'), np.float32) / 255
            start = np.where(keep[..., None], drawn, gray)
            repaint = Image.fromarray((~keep * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))
            to_sd = lambda im: im.crop(box).resize((step12.SIZE, step12.SIZE), Image.LANCZOS)
            prompt, negative = step12.view_prompt(step12.SUBJECTS[a.model], v['name'])
            img = pipe(prompt, negative_prompt=negative,                    # 3. paint the rest
                       image=to_sd(Image.fromarray((start * 255).astype(np.uint8))), mask_image=to_sd(repaint),
                       control_image=step12.control_map(mv, k, 'depth', box), strength=1.0,
                       num_inference_steps=step12.STEPS, guidance_scale=step12.GUIDANCE,
                       generator=torch.Generator('cpu').manual_seed(seed * 100 + k)).images[0]
            rgb = np.asarray(img)
            border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
            canvas = Image.new('RGB', (N, N), tuple(int(c) for c in np.median(border, 0)))
            canvas.paste(img.resize((bw, bh), Image.LANCZOS), box[:2])
            new = np.asarray(canvas, np.float32) / 255
            soft = np.asarray(Image.fromarray((keep * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)),
                              np.float32)[..., None] / 255 * keep[..., None]
            view_img = soft * drawn + (1 - soft) * new                       # kept pixels stay exactly as painted
            Image.fromarray((np.clip(view_img, 0, 1) * 255).astype(np.uint8)).save(out / f'view{k}.png')
            # 4. copy the new paint onto texels that weren't painted yet
            c = bilinear(view_img, img_xy[i][..., 0] * N - 0.5, (1 - img_xy[i][..., 1]) * N - 0.5)
            w = trust[i] * (weight < PAINTED)
            tex = np.where(w[..., None] > 0, (tex * weight[..., None] + c * w[..., None])
                           / np.maximum(weight + w, 1e-6)[..., None], tex)
            weight = weight + w
            time.sleep(a.rest)
        print(f'{a.model} in order, seed {seed}: 6 views in {time.time() - t0:.0f}s', flush=True)
    print('STEP15 OK')


if __name__ == '__main__':
    main()
