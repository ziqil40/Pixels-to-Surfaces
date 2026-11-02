"""Draws two explainer figures for image quilting, using the course code on the zebra sample.

  tile_library.png  - what the tile library is
  stitch.png        - how stitch() cuts the seam between two overlapping tiles

Run:  python3 explainers/make_quilting_figures.py
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
from course_quilting import sample_tiles, shortest_path, stitch, topkmatch  # noqa: E402

OUT = Path(__file__).resolve().parent
T, O, K = 48, 16, 5            # tile size, overlap, top-k
sample = np.asarray(Image.open(ROOT / 'suzanne/synthesis/sample_zebra.png').convert('RGB'), np.float32) / 255
H, W = sample.shape[:2]
ncols = W - T + 1
INK, MUTED, RED = (30, 33, 40), (95, 100, 112), (220, 40, 40)
WINDOW_COLORS = [(240, 140, 30), (40, 150, 220), (60, 175, 90)]


def font(size, bold=False):
    name = 'Arial Bold.ttf' if bold else 'Arial.ttf'
    try:
        return ImageFont.truetype(f'/System/Library/Fonts/Supplemental/{name}', size)
    except OSError:
        return ImageFont.load_default()


def to_img(arr, scale):
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    return im.resize((im.width * scale, im.height * scale), Image.NEAREST)


def heat(cost):
    # dark blue (tiles agree) -> yellow (tiles differ)
    c = (cost / cost.max())[..., None]
    lo, mid, hi = np.array([0.08, 0.10, 0.25]), np.array([0.85, 0.25, 0.25]), np.array([1.0, 0.92, 0.3])
    return np.where(c < 0.5, lo + (mid - lo) * c * 2, mid + (hi - mid) * (c - 0.5) * 2)


np.random.seed(0)
tiledb = sample_tiles(sample, (T, T), randomize=False)     # tile index = row * ncols + col


def tile_at(r, c):
    return tiledb[r * ncols + c].reshape(T, T, 3)


# ---------------------------------------------------------------------------------
# Figure 1: the tile library
# ---------------------------------------------------------------------------------
S = 4
fig = Image.new('RGB', (1480, 620), 'white')
d = ImageDraw.Draw(fig)
d.text((30, 24), 'The tile library: every 48 × 48 square of the sample, at every position', font=font(30, True), fill=INK)

sx, sy = 30, 110
fig.paste(to_img(sample, S), (sx, sy))
d.text((sx, sy - 34), f'Sample ({W} × {H} pixels)', font=font(22, True), fill=INK)
windows = [(0, 0), (0, 1), (30, 60)]
for (r, c), col in zip(windows, WINDOW_COLORS):
    d.rectangle([sx + c * S, sy + r * S, sx + (c + T) * S - 1, sy + (r + T) * S - 1], outline=col, width=4)
notes = ['tile at row 0, column 0', 'tile at row 0, column 1 (shifted 1 px)', 'tile at row 30, column 60']
for i, (txt, col) in enumerate(zip(notes, WINDOW_COLORS)):
    y = sy + H * S + 24 + i * 30
    d.rectangle([sx, y + 4, sx + 18, y + 22], fill=col)
    d.text((sx + 28, y), txt, font=font(20), fill=INK)

lx = 560
n_r, n_c = H - T + 1, ncols
d.text((lx, sy - 34), f'Library: {n_r} × {n_c} = {n_r * n_c:,} tiles', font=font(22, True), fill=INK)
picks = [(0, 0), (0, 1), (30, 60), (5, 10), (12, 40), (47, 68), (20, 20), (40, 5), (8, 55), (25, 33)]
ts = 2
for i, (r, c) in enumerate(picks):
    x = lx + (i % 5) * (T * ts + 70)
    y = sy + (i // 5) * (T * ts + 56)
    fig.paste(to_img(tile_at(r, c), ts), (x, y))
    if i < 3:
        d.rectangle([x - 3, y - 3, x + T * ts + 2, y + T * ts + 2], outline=WINDOW_COLORS[i], width=3)
    d.text((x, y + T * ts + 6), f'#{r * ncols + c:,}', font=font(17), fill=MUTED)
d.text((lx + 5 * (T * ts + 70) - 50, sy + T * ts // 2 + 40), '…', font=font(40), fill=MUTED)
d.multiline_text((lx, sy + 2 * (T * ts + 56) + 6),
                 'Neighboring tiles overlap almost completely: #0 and #1 differ by one column of pixels.\n'
                 'Each tile is stored as one row of the array tiledb (48 × 48 × 3 = 6,912 numbers).\n'
                 'Tiles are copied out of the library, never used up, so one tile can appear\n'
                 'many times in the output. That is why the output can be much bigger than the sample.',
                 font=font(19), fill=INK, spacing=8)
fig.save(OUT / 'tile_library.png')

# ---------------------------------------------------------------------------------
# Figure 2: stitch
# ---------------------------------------------------------------------------------
# Tile A sits near the right edge of the sample, so its exact continuation isn't in the
# library and the best matches are good but imperfect, which is the normal case.
A = tile_at(20, 60)
right_ind = np.ravel_multi_index(np.where(np.mgrid[0:T, 0:T, 0:3][1] >= T - O), (T, T, 3))
left_ind = np.ravel_multi_index(np.where(np.mgrid[0:T, 0:T, 0:3][1] < O), (T, T, 3))
np.random.seed(3)
matches = topkmatch(A.reshape(-1)[right_ind], tiledb[:, left_ind], K)
B = tiledb[matches[np.random.randint(0, K)]].reshape(T, T, 3)

cost = np.abs(A[:, -O:] - B[:, :O]).sum(2)
seam = shortest_path(cost)
seam_result = stitch(A, B, O)
straight = np.concatenate([A[:, :T - O // 2], B[:, O // 2:]], axis=1)

S = 5
y1 = 170
y3 = y1 + T * S + 160
fig = Image.new('RGB', (1480, y3 + T * S + 80), 'white')
d = ImageDraw.Draw(fig)
d.text((30, 24), 'How stitch() joins two tiles', font=font(30, True), fill=INK)

# Panel 1: the two tiles and their overlap strips
d.text((30, 90), '1. Two tiles that will overlap by 16 pixels', font=font(21, True), fill=INK)
ax, bx = 30, 30 + T * S + 70
fig.paste(to_img(A, S), (ax, y1)); fig.paste(to_img(B, S), (bx, y1))
d.rectangle([ax + (T - O) * S, y1, ax + T * S - 1, y1 + T * S - 1], outline=WINDOW_COLORS[0], width=4)
d.rectangle([bx, y1, bx + O * S - 1, y1 + T * S - 1], outline=WINDOW_COLORS[1], width=4)
d.text((ax, y1 + T * S + 8), 'Tile A (already placed)', font=font(19), fill=INK)
d.text((bx, y1 + T * S + 8), 'Tile B (the new tile)', font=font(19), fill=INK)
d.multiline_text((ax, y1 + T * S + 40), 'B came from the library: it is one of the 5 tiles whose left strip best matches\n'
                 "A's right strip (smallest squared difference), picked at random among those 5.",
                 font=font(17), fill=MUTED, spacing=4)
d.text((ax + (T - O) * S, y1 - 26), 'right strip', font=font(17), fill=WINDOW_COLORS[0])
d.text((bx, y1 - 26), 'left strip', font=font(17), fill=WINDOW_COLORS[1])

# Panel 2: cost map + seam
px = bx + T * S + 120
CS = 10
d.text((px, 90), '2. Where should the cut go?', font=font(21, True), fill=INK)
d.text((px, y1 - 26), 'cost = |A strip − B strip|', font=font(17, True), fill=INK)
cost_img = to_img(heat(cost), CS // 2)                      # 16 x 48 -> 80 x 240
cost_img = cost_img.resize((O * CS, T * S), Image.NEAREST)
fig.paste(cost_img, (px, y1))
cd = ImageDraw.Draw(fig)
pts = [(px + (seam[i] + 0.5) * CS, y1 + (i + 0.5) * S) for i in range(T)]
cd.line(pts, fill=(255, 255, 255), width=6); cd.line(pts, fill=RED, width=3)
d.multiline_text((px + O * CS + 24, y1 + 10),
                 'Cost of cutting at each pixel of the\n'
                 'overlap zone:\n\n'
                 'dark  = A and B look alike here\n'
                 'bright = they differ\n\n'
                 'Red line: shortest_path() finds the\n'
                 'top-to-bottom path with the lowest\n'
                 'total cost (dynamic programming),\n'
                 'moving at most 1 column per row.',
                 font=font(19), fill=INK, spacing=6)

# Panel 3: results
d.text((30, y3 - 50), '3. Result: left of the cut comes from A, right of the cut from B', font=font(21, True), fill=INK)
rw = (2 * T - O) * S
items = [(straight, 'Straight cut down the middle'), (seam_result, 'Cut along the red path (stitch)'), (seam_result, 'Same, with the cut drawn in')]
for i, (img, label) in enumerate(items):
    x = 30 + i * (rw + 60)
    fig.paste(to_img(img, S), (x, y3))
    d.text((x, y3 + T * S + 8), label, font=font(19), fill=INK)
    if i == 0:
        cx = x + (T - O // 2) * S
        d.line([(cx, y3 - 10), (cx, y3)], fill=RED, width=3); d.line([(cx, y3 + T * S), (cx, y3 + T * S + 4)], fill=RED, width=3)
    if i == 2:
        pts = [(x + (T - O + seam[r] + 0.5) * S, y3 + (r + 0.5) * S) for r in range(T)]
        d.line(pts, fill=(255, 255, 255), width=6); d.line(pts, fill=RED, width=3)
    # mark where the overlap zone is
    zx = x + (T - O) * S
    d.line([(zx, y3 + T * S + 36), (zx + O * S, y3 + T * S + 36)], fill=MUTED, width=2)
    d.text((zx, y3 + T * S + 40), 'overlap zone', font=font(16), fill=MUTED)
fig.save(OUT / 'stitch.png')
print('saved', OUT / 'tile_library.png', OUT / 'stitch.png', '| seam cost', round(float(cost[np.arange(T), seam].sum()), 1),
      'vs straight', round(float(cost[:, O // 2].sum()), 1))
