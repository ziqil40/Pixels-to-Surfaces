"""Step 8 (plain Python): which UV pieces each of the 6 views sees, and whether the views agree.

Part 1, no Gemini images needed (suzanne/multiview/coverage/):
  view{k}_uv.png       - the UV layout with the parts view k sees clearly in white
  overlap_count.png    - how many views see each part clearly (red = none, white = one,
                         darker blue = more)
  coverage.json        - the same as numbers, plus how much each pair of views overlaps

Part 2, for every folder in <model>/multiview/ that holds view1.png ... view6.png
(standin_unlit, standin_lit, gemini_side, gemini_side_aligned and gemini_side_mixed from step 9,
and the Stable Diffusion sets sd_* from step 12), in results/<folder>/:
  disagreement_uv.png  - where two or more views see the same spot clearly: how different
                         their colors are (color difference in CIELAB, "Delta E")
  combined_texture.png - all 6 views blended into one texture, each weighted by how
                         clearly it saw each spot
  vote_texture.png     - Gemini folders only: majority vote instead of a blend. At each spot,
                         every view backs the views whose color is close to its own, with its
                         weight; the color with the most support wins, and only the views that
                         agree with it are averaged. A view outvoted at a spot is left out there
                         instead of being mixed in, so brown and cream don't blend into tan.
  stats.json           - median difference, share of the overlap that clearly disagrees,
                         the median hue difference (ignores brightness, so it is much less
                         affected by painted-in lighting), and the numbers for every pair of views

"Seen clearly" = facing within 60 degrees of the camera and not blocked, the same rule as the
coverage study. Colors are blended with the same 53-70 degree ramp as step 2.

Run:  python3 scripts/8_compare_views.py [model]   (model defaults to suzanne)
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from texture_utils import bilinear, pad_islands

ROOT = Path(__file__).resolve().parent.parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'suzanne'
SYN = ROOT / MODEL / 'synthesis'
MV = ROOT / MODEL / 'multiview'
N = 1024
CLEAR_COS = 0.5
KEEP_FULL, KEEP_NONE = 0.60, 0.35
DE_CLEAR = 10            # Delta E above this: clearly different colors (2.3 is barely noticeable)
MIN_CHROMA = 8           # hue is only measured where both colors are colorful enough (not gray/black/white)
NOT_VIEWS = {'inputs', 'sd_maps', 'outline', 'coverage', 'results'}
FOLDERS = sorted((d.name for d in MV.iterdir() if d.is_dir() and d.name not in NOT_VIEWS
                  and all((d / f'view{k}.png').exists() for k in range(1, 7))),
                 key=lambda f: (not f.startswith('standin'), f))
AGREE = 25               # two colors agree if they differ by less than this (lightness counts half,
                         # so painted-in light and shadow matter less than a change of color).
                         # 15 split the same fur into patches by shading; 35 was almost the blend.
GUTTER = np.array([0.42, 0.44, 0.48])
OVERLAP_COLORS = np.array([[0.80, 0.25, 0.22], [0.95, 0.95, 0.95], [0.68, 0.82, 0.93], [0.45, 0.66, 0.87],
                           [0.25, 0.48, 0.77], [0.13, 0.32, 0.60], [0.06, 0.18, 0.42]])


def save(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)


def srgb_to_lab(rgb):
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    # written out per channel: a large "@" here crashes numpy's math library on macOS
    xyz = np.stack([(0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047,
                    0.2126 * r + 0.7152 * g + 0.0722 * b,
                    (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883], -1)
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def majority_vote(colors, lab, w):
    # agree[i, j]: view i's and view j's colors are close at this spot
    lab_w = lab * np.array([0.5, 1, 1], np.float32)
    agree = np.ones((K, K) + w.shape[1:], bool)
    for i, j in combinations(range(K), 2):
        agree[i, j] = agree[j, i] = np.linalg.norm(lab_w[i] - lab_w[j], axis=-1) < AGREE
    support = (agree * w[None]).sum(1)                   # weight of all views backing view i's color
    winner = np.where(w > 0, support, -1).argmax(0)      # only a view that sees the spot can win
    keep = np.take_along_axis(agree, winner[None, None], 0)[0] * w
    ksum = keep.sum(0)[..., None]
    voted = np.where(ksum > 1e-3, (keep[..., None] * colors).sum(0) / np.maximum(ksum, 1e-3), 0.5)
    outvoted = ((w > 0) & (keep == 0)).any(0)            # some view that sees the spot was left out
    return voted, outvoted


def heat(de, top=25):
    # dark blue (colors agree) -> red -> yellow (colors differ by top or more)
    c = np.clip(de / top, 0, 1)[..., None]
    lo, mid, hi = np.array([0.08, 0.10, 0.30]), np.array([0.85, 0.25, 0.25]), np.array([1.0, 0.92, 0.3])
    return np.where(c < 0.5, lo + (mid - lo) * c * 2, mid + (hi - mid) * (c - 0.5) * 2)


# --- Where every UV pixel sits on the model, and how each view sees it ----------------------
raster = np.load(SYN / 'atlas_raster.npz')
tri_id, bary = raster['tri_id'], raster['bary']
covered = tri_id >= 0
tid = np.where(covered, tri_id, 0)
tri_vert = np.load(SYN / 'mesh_data.npz')['tri_vert']
vd = np.load(MV / 'views_data.npz')
views = json.loads((MV / 'views.json').read_text())
K = len(views)


def per_texel(per_vertex):
    v = per_vertex[tri_vert][tid]
    return (v * bary).sum(2) if v.ndim == 3 else (v * bary[..., None]).sum(2)


clear = np.zeros((K, N, N), bool)
trust = np.zeros((K, N, N), np.float32)
img_xy = np.zeros((K, N, N, 2), np.float32)
for k in range(K):
    f = per_texel(vd['facing'][k])
    vis = per_texel(vd['visible'][k])
    clear[k] = (f >= CLEAR_COS) & (vis > 0.5) & covered
    trust[k] = np.clip((f - KEEP_NONE) / (KEEP_FULL - KEEP_NONE), 0, 1) * np.clip(vis, 0, 1) * covered
    img_xy[k] = per_texel(vd['coords'][k])

# --- Part 1: which UV pieces each view sees --------------------------------------------------
for k in range(K):
    img = np.zeros((N, N, 3)); img[clear[k]] = 1; img[~covered] = GUTTER
    save(img, MV / 'coverage' / f'view{k + 1}_uv.png')
count = clear.sum(0)
overlap = OVERLAP_COLORS[count]
save(np.where(covered[..., None], overlap, GUTTER), MV / 'coverage' / 'overlap_count.png')
save(pad_islands(overlap, covered), MV / 'coverage' / 'overlap_texture.png')

share = lambda m: float(m[covered].mean())
coverage = {
    'per_view': {v['name']: share(clear[k]) for k, v in enumerate(views)},
    'seen_by_at_least_one': share(count >= 1),
    'seen_by_two_or_more': share(count >= 2),
    'by_number_of_views': {n: share(count == n) for n in range(K + 1)},
    'pairs_both_see': {f'{i + 1}-{j + 1}': share(clear[i] & clear[j]) for i, j in combinations(range(K), 2)},
}
(MV / 'coverage' / 'coverage.json').write_text(json.dumps(coverage, indent=2))
print('coverage:', {k: round(v, 3) for k, v in coverage['per_view'].items()},
      '| at least one', round(coverage['seen_by_at_least_one'], 3),
      '| two or more', round(coverage['seen_by_two_or_more'], 3))

# --- Part 2: do the views agree? ---------------------------------------------------------------
for folder in FOLDERS:
    paths = [MV / folder / f'view{k + 1}.png' for k in range(K)]
    if not all(p.exists() for p in paths):
        print(f'{folder}: skipped (needs view1.png ... view{K}.png)')
        continue
    colors = np.zeros((K, N, N, 3), np.float32)
    for k, p in enumerate(paths):
        im = Image.open(p).convert('RGB')
        if im.size != (1024, 1024):        # Gemini sometimes changes the size; the outline check reports it
            im = im.resize((1024, 1024), Image.LANCZOS)
        img = np.asarray(im, np.float32) / 255
        colors[k] = bilinear(img, img_xy[k, ..., 0] * 1024 - 0.5, (1 - img_xy[k, ..., 1]) * 1024 - 0.5)
    lab = srgb_to_lab(colors)

    de_sum = np.zeros((N, N), np.float32); de_n = np.zeros((N, N), np.float32)
    pairs, hue_diffs = {}, []
    chroma = np.linalg.norm(lab[..., 1:], axis=-1)
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    for i, j in combinations(range(K), 2):
        both = clear[i] & clear[j]
        if both.sum() < 500:               # too little shared surface to compare
            continue
        de = np.linalg.norm(lab[i] - lab[j], axis=-1)
        de_sum[both] += de[both]; de_n[both] += 1
        # Hue difference ignores brightness, so painted-in light and shadow affect it much less
        colorful = both & (chroma[i] >= MIN_CHROMA) & (chroma[j] >= MIN_CHROMA)
        dh = np.abs((hue[i] - hue[j] + 180) % 360 - 180)[colorful]
        hue_diffs.append(dh)
        pairs[f'{i + 1}-{j + 1}'] = {'median_delta_e': float(np.median(de[both])), 'shared_surface': share(both),
                                     'median_hue_difference_deg': float(np.median(dh)) if dh.size else None}
    seen_twice = de_n > 0
    de_mean = np.where(seen_twice, de_sum / np.maximum(de_n, 1), 0)

    vis_img = np.where(seen_twice[..., None], heat(de_mean), 0.55)
    save(np.where(covered[..., None], vis_img, GUTTER), MV / 'results' / folder / 'disagreement_uv.png')
    save(pad_islands(vis_img, covered), MV / 'results' / folder / 'disagreement_texture.png')

    w = trust[..., None]
    wsum = w.sum(0)
    combined = np.where(wsum > 1e-3, (w * colors).sum(0) / np.maximum(wsum, 1e-3), 0.5)
    save(pad_islands(combined, covered), MV / 'results' / folder / 'combined_texture.png')
    if folder.startswith('gemini'):
        voted, outvoted = majority_vote(colors, lab, trust)
        save(pad_islands(voted, covered), MV / 'results' / folder / 'vote_texture.png')

    stats = {
        'median_delta_e': float(np.median(de_mean[seen_twice])),
        'share_clearly_different': float((de_mean[seen_twice] > DE_CLEAR).mean()),
        'clearly_different_threshold': DE_CLEAR,
        'median_hue_difference_deg': float(np.median(np.concatenate(hue_diffs))) if sum(h.size for h in hue_diffs) else None,
        'share_measured_for_hue': float(sum(h.size for h in hue_diffs) / max(1, sum(pairs[p]['shared_surface'] for p in pairs) * covered.sum())),
        'pairs': pairs,
    }
    stats['share_unseen'] = share(wsum[..., 0] <= 1e-3)   # no view sees it: plain gray
    if folder.startswith('gemini'):
        stats['share_outvoted'] = share(outvoted)    # surface where the vote left out at least one view
    (MV / 'results' / folder / 'stats.json').write_text(json.dumps(stats, indent=2))
    print(f'{folder}: median Delta E {stats["median_delta_e"]:.1f}, '
          f'{stats["share_clearly_different"]:.0%} of the shared surface differs by more than {DE_CLEAR}, '
          f'median hue difference {stats["median_hue_difference_deg"]:.1f} deg')
print('STEP8 OK')
