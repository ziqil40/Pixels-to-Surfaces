"""Step 9 (plain Python): does Gemini keep the model's outline? Then line each image up with it.

Compares the outline of the model in a Gemini image with the exact outline from Blender
(inputs/view{k}_mask.png). The Gemini outline is found by flood-filling the background in
from the image border; everything the fill can't reach is the model. Gemini sometimes draws a
background that is lighter in the middle, so the background is modeled as a smooth surface
fitted to the pixels the fill has reached, and the fill is repeated. Gaps up to 16 px are then
closed, because dark stripes in shadow can look like the dark background and let the fill
leak into the model. Only the largest connected piece is kept: the toy is one piece, and a
shadow Gemini draws on the floor below it is a separate one.

Reports IoU (overlap of the two outlines; 100% = identical) and saves an overlay:
gray = both agree, red = model area Gemini left out, blue = area Gemini added.

Lining up: Gemini sometimes draws the toy larger or off-center. Each image in gemini_side/ is
scaled and shifted until its outline overlaps the model's outline as much as possible (highest
IoU), and saved to gemini_side_aligned/. Step 8 then uses those images too, so each color
lands on the part of the model it was painted for. Only size and position are fixed; if Gemini
drew a part in a different shape, that stays.

Lining up the front view by its outline moves the face off the model (Gemini's extra size there
is fur and ears, not a bigger face), so gemini_side_mixed/ keeps the front view as Gemini drew
it and uses the lined-up images for views 2-6.

Checks last week's front-view images (suzanne_gemini.png, zebra.jpeg), the 6-view images in
multiview/gemini_side/, the lined-up versions, and week 3's Gemini images made from shape maps
(gemini_lines/, gemini_depth/, gemini_normal/; checked only, not lined up). (Week 3's image sets are scored by step 14
instead: Stable Diffusion paints shaded photo backgrounds that this color-based fill can't follow.)
Run:  python3 scripts/9_outline_check.py [model]   (before step 8; model defaults to suzanne)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'suzanne'
SUZ = ROOT / MODEL
MV = SUZ / 'multiview'
OUT = MV / 'outline'
OUT.mkdir(parents=True, exist_ok=True)
BG_TOLERANCE = 0.06
CLOSE_PX = 8


def close_gaps(mask, r=CLOSE_PX):
    # Morphological closing: grow the mask by r pixels, then shrink it back
    for grow in (True, False):
        for _ in range(r):
            m = mask.copy()
            if grow:
                m[1:] |= mask[:-1]; m[:-1] |= mask[1:]; m[:, 1:] |= mask[:, :-1]; m[:, :-1] |= mask[:, 1:]
            else:
                m[1:] &= mask[:-1]; m[:-1] &= mask[1:]; m[:, 1:] &= mask[:, :-1]; m[:, :-1] &= mask[:, 1:]
            mask = m
    return mask


def reference_mask(view):
    return np.asarray(Image.open(MV / 'inputs' / f'view{view}_mask.png'))[..., 3] > 127


def grow(filled, allowed):
    # Spread from the filled pixels to neighboring allowed pixels until nothing changes
    while True:
        grown = filled.copy()
        grown[1:] |= filled[:-1]; grown[:-1] |= filled[1:]; grown[:, 1:] |= filled[:, :-1]; grown[:, :-1] |= filled[:, 1:]
        grown &= allowed
        if (grown == filled).all():
            return filled
        filled = grown


def flood_from_border(bg_like):
    filled = np.zeros_like(bg_like)
    filled[0], filled[-1], filled[:, 0], filled[:, -1] = bg_like[0], bg_like[-1], bg_like[:, 0], bg_like[:, -1]
    return grow(filled, bg_like)


def largest_piece(mask):
    best, rest = np.zeros_like(mask), mask.copy()
    while rest.sum() > best.sum():
        # Start from the pixel closest to the middle of what is left, and take its whole piece
        ys, xs = np.nonzero(rest)
        i = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
        piece = np.zeros_like(mask); piece[ys[i], xs[i]] = True
        piece = grow(piece, rest)
        if piece.sum() > best.sum():
            best = piece
        rest &= ~piece
    return best


def gemini_mask(img):
    y, x = np.mgrid[0:img.shape[0], 0:img.shape[1]] / max(img.shape[:2])
    terms = [np.ones_like(x), x, y, x * x, x * y, y * y]   # smooth (quadratic) surface
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    bg = np.median(border, axis=0)
    for _ in range(3):
        filled = flood_from_border(np.abs(img - bg).max(axis=2) < BG_TOLERANCE)
        coef = np.linalg.lstsq(np.stack([t[filled][::17] for t in terms], axis=1), img[filled][::17], rcond=None)[0]
        bg = sum(t[..., None] * c for t, c in zip(terms, coef))   # elementwise: big "@" segfaults here
    filled = flood_from_border(np.abs(img - bg).max(axis=2) < BG_TOLERANCE)
    return largest_piece(close_gaps(~filled))


def load(path, size):
    return Image.open(path).convert('RGB').resize(size, Image.LANCZOS)


def iou(a, b):
    return float((a & b).sum() / (a | b).sum())


def check(name, path, view):
    ref = reference_mask(view)
    size_in = Image.open(path).size
    gem = gemini_mask(np.asarray(load(path, ref.shape[::-1]), np.float32) / 255)
    overlay = np.full(ref.shape + (3,), 0.12)
    overlay[ref & gem] = 0.62
    overlay[ref & ~gem] = (0.90, 0.25, 0.22)
    overlay[~ref & gem] = (0.25, 0.50, 0.95)
    Image.fromarray((overlay * 255).astype(np.uint8)).save(OUT / f'{name}_overlay.png')
    return {'image': str(path.relative_to(ROOT)), 'view': view, 'size': list(size_in), 'iou': iou(ref, gem),
            'left_out_px': int((ref & ~gem).sum()), 'added_px': int((~ref & gem).sum()),
            'model_px': int(ref.sum())}


def warp(im, scale, center_from, center_to, resample, fill):
    # Scale the image by `scale` around center_from and move that point to center_to
    (fx, fy), (tx, ty) = center_from, center_to
    return im.transform(im.size, Image.AFFINE, (1 / scale, 0, fx - tx / scale, 0, 1 / scale, fy - ty / scale),
                        resample=resample, fillcolor=fill)


def align(src, dst, view):
    """Scale and shift src so its outline matches the model's outline best; save it as dst."""
    ref = reference_mask(view)
    im = load(src, ref.shape[::-1])
    gem = gemini_mask(np.asarray(im, np.float32) / 255)
    mask_im = Image.fromarray(gem)
    # First guess: make the two outlines the same area, with their centers on top of each other
    ys, xs = np.nonzero(gem); yr, xr = np.nonzero(ref)
    center_from = (xs.mean(), ys.mean())
    params = [np.sqrt(ref.sum() / gem.sum()), xr.mean(), yr.mean()]   # scale, center x, center y
    score = lambda p: iou(ref, np.asarray(warp(mask_im, p[0], center_from, p[1:], Image.NEAREST, 0)))
    best = score(params)
    # Then nudge the scale and position, one at a time, while the overlap keeps improving
    for scale_step, px_step in [(0.04, 16), (0.02, 8), (0.01, 4), (0.005, 2), (0.0025, 1)]:
        improved = True
        while improved:
            improved = False
            for i, step in [(0, scale_step), (1, px_step), (2, px_step)]:
                for sign in (1, -1):
                    trial = list(params); trial[i] += sign * step
                    s = score(trial)
                    if s > best:
                        best, params, improved = s, trial, True
    rgb = np.asarray(im)
    fill = tuple(int(c) for c in np.median(np.concatenate([rgb[0], rgb[-1]]), axis=0))
    dst.parent.mkdir(parents=True, exist_ok=True)
    warp(im, params[0], center_from, params[1:], Image.BICUBIC, fill).save(dst)
    return {'scale': params[0], 'shift_px': [params[1] - center_from[0], params[2] - center_from[1]]}


results = {}
if MODEL == 'suzanne':
    for name, path in [('fur_front', SUZ / 'suzanne_gemini.png'), ('zebra_front', SUZ / 'zebra.jpeg')]:
        results[name] = check(name, path, 1)
for k in range(1, 7):
    src = MV / 'gemini_side' / f'view{k}.png'
    if not src.exists():
        continue
    dst = MV / 'gemini_side_aligned' / f'view{k}.png'
    results[f'gemini_side_view{k}'] = check(f'gemini_side_view{k}', src, k)
    moved = align(src, dst, k)
    results[f'gemini_side_aligned_view{k}'] = {**check(f'gemini_side_aligned_view{k}', dst, k), **moved}
    mixed = MV / 'gemini_side_mixed' / f'view{k}.png'
    mixed.parent.mkdir(exist_ok=True)
    shutil.copyfile(src if k == 1 else dst, mixed)
for folder in ['gemini_lines', 'gemini_depth', 'gemini_normal']:   # week 3: Gemini given shape maps (check only)
    for k in range(1, 7):
        src = MV / folder / f'view{k}.png'
        if src.exists():
            results[f'{folder}_view{k}'] = check(f'{folder}_view{k}', src, k)
(OUT / 'outline.json').write_text(json.dumps(results, indent=2))
for name, r in results.items():
    print(f"{name}: IoU {r['iou']:.1%}, left out {r['left_out_px']} px, added {r['added_px']} px "
          f"(model is {r['model_px']} px), image size {r['size'][0]}x{r['size'][1]}"
          + (f", scaled by {r['scale']:.2f}" if 'scale' in r else ''))
print('STEP9 OK')
