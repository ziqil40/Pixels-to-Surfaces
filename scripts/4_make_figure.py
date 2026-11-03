"""Step 4 (plain Python): combine the renders into one labeled comparison figure.

Run:  python3 scripts/4_make_figure.py
Output (in suzanne/synthesis/):
  comparison_figure.png               - rows A, B and the final result
  comparison_figure_all_versions.png  - every version, rows A-F
  zebra_figure.png                    - same layout as comparison_figure.png, zebra texture
  zebra_seams_figure.png              - zebra result next to a map of the UV pieces
  row_E_figure.png
  6-view experiment: multiview_inputs_figure.png, uv_coverage_figure.png, overlap_figure.png,
  consistency_figure.png, and (once the Gemini images exist) multiview_gemini*_figure.png,
  combined_figure.png, fixes_figure.png (lining up and majority vote), lineup_figure.png
  (three ways of lining up)
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / 'suzanne' / 'synthesis'
# The figure for slides and the report: the untextured model, the projection, what the camera
# saw, and the final result
ROWS = [
    ('untextured', 'Original model\n(no texture)'),
    ('projection', 'A. Projection only\n(manual result)'),
    ('coverage', 'B. What the camera saw\ngreen = clearly, red = badly/never'),
    ('v3_surface', 'C. Result: Gemini where\nseen clearly, quilted\nfur everywhere else'),
]
# Every version tried in rounds 1-3
ALL_ROWS = [
    ('projection', 'A. Projection only\n(manual result)'),
    ('coverage', 'B. What the camera saw\ngreen = clearly, red = badly/never'),
    ('v1_single', 'C. + quilted fur\n(one brown sample)'),
    ('v2_guided', 'D. + quilted fur, guided\n(nearest seen spot picks\nbrown or cream)'),
    ('v3_surface', 'E. + quilted fur, guided\nalong the surface\n(brown/cream spreads\nacross the mesh)'),
    ('v3_course', 'F. same as E, fur made\nwith the course-assignment\nquilting code'),
]
# Same layout and labels as ROWS, with Gemini's zebra texture instead of the fur. The zebra
# texture has one pattern everywhere, so the brown/cream choice in v3 has nothing to decide
# and zebra_course is the same pipeline with stripes as the only fill texture.
ZEBRA_ROWS = [
    ('untextured', 'Original model\n(no texture)'),
    ('zebra_projection', 'A. Projection only\n(manual result)'),
    ('coverage', 'B. What the camera saw\ngreen = clearly, red = badly/never'),
    ('zebra_course', 'C. Result: Gemini where\nseen clearly, quilted\nfur everywhere else'),
]
ZEBRA_SEAM_ROWS = [
    ('zebra_projection', 'Zebra: projection only'),
    ('zebra_course', 'Zebra + quilted stripes\n(course-assignment code)'),
    ('uv_pieces', 'Where the flattened\nUV pieces meet\n(color jump = seam)'),
]
ANGLES = [0, 45, 90, 180]
CROP = (150, 200, 874, 844)   # Suzanne's area in the 1024x1024 renders
TILE, LABEL_W, HEAD_H, PAD = 300, 330, 50, 6


def font(size):
    for path in ['/System/Library/Fonts/Supplemental/Arial.ttf', '/System/Library/Fonts/Helvetica.ttc']:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


th = round(TILE * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0]))


def make_figure(rows, name, legend=None):
    rows = [r for r in rows if (OUT / 'renders' / f'{r[0]}_000.png').exists()]
    if not rows:
        return
    legend_h = 60 if legend else 0
    W = LABEL_W + len(ANGLES) * (TILE + PAD)
    H = HEAD_H + len(rows) * (th + PAD) + legend_h
    fig = Image.new('RGB', (W, H), 'white')
    draw = ImageDraw.Draw(fig)
    for c, angle in enumerate(ANGLES):
        draw.text((LABEL_W + c * (TILE + PAD) + TILE // 2, HEAD_H // 2), f'{angle}°', fill='black',
                  font=font(26), anchor='mm')
    for r, (key, label) in enumerate(rows):
        y = HEAD_H + r * (th + PAD)
        draw.multiline_text((12, y + th // 2), label, fill='black', font=font(19), anchor='lm', spacing=6)
        for c, angle in enumerate(ANGLES):
            tile = Image.open(OUT / 'renders' / f'{key}_{angle:03d}.png').convert('RGB').crop(CROP).resize((TILE, th), Image.LANCZOS)
            fig.paste(tile, (LABEL_W + c * (TILE + PAD), y))
    if legend:
        draw_legend(draw, legend, LABEL_W, H - legend_h + 16)
    fig.save(OUT / name)
    print('saved', OUT / name, fig.size)


def draw_legend(draw, legend, x, y):
    for color, text in legend:
        draw.rectangle([x, y, x + 24, y + 24], fill=tuple(int(c * 255) for c in color), outline=(120, 120, 120))
        draw.text((x + 32, y + 2), text, fill='black', font=font(19))
        x += 44 + int(draw.textlength(text, font=font(19)))


MV = OUT.parent / 'multiview'
VIEW_NAMES = ['front', 'back, from below', 'top', 'right side', 'left side', 'back, from above']
OVERLAP_LEGEND = [((0.80, 0.25, 0.22), 'no view'), ((0.95, 0.95, 0.95), '1 view'), ((0.68, 0.82, 0.93), '2'),
                  ((0.45, 0.66, 0.87), '3'), ((0.25, 0.48, 0.77), '4'), ((0.13, 0.32, 0.60), '5'), ((0.06, 0.18, 0.42), '6 views')]
DE_LEGEND = [((0.08, 0.10, 0.30), 'colors agree'), ((0.85, 0.25, 0.25), 'differ (Delta E 12)'),
             ((1.0, 0.92, 0.3), 'differ a lot (25+)'), ((0.55, 0.55, 0.55), 'seen by fewer than 2 views')]


def make_view_grid(name, rows, top_labels, side_labels, extra=None):
    # Small grid of square images: rows of 6 (plus an optional extra column)
    S, LW, HH = 230, 210, 64
    ncols = 6 + (1 if extra else 0)
    fig = Image.new('RGB', (LW + ncols * (S + PAD) + 10, HH + len(rows) * (S + PAD)), 'white')
    draw = ImageDraw.Draw(fig)
    for c, label in enumerate(top_labels):
        draw.multiline_text((LW + c * (S + PAD) + S // 2, HH // 2), label, fill='black', font=font(18), anchor='mm', align='center')
    for r, (row, label) in enumerate(zip(rows, side_labels)):
        y = HH + r * (S + PAD)
        draw.multiline_text((12, y + S // 2), label, fill='black', font=font(18), anchor='lm', spacing=5)
        for c, im in enumerate(row):
            if im is not None:
                fig.paste(im.convert('RGB').resize((S, S), Image.LANCZOS), (LW + c * (S + PAD), y))
    fig.save(OUT / name)
    print('saved', OUT / name, fig.size)


def view_crop(path):
    # Same framing as the gray inputs; an image Gemini resized is shown whole
    im = Image.open(path)
    return im.crop((152, 152, 872, 872)) if im.size == (1024, 1024) else im


make_figure(ROWS, 'comparison_figure.png')

# --- 6-view experiment -------------------------------------------------------------------
if (MV / 'inputs' / 'view1_gray.png').exists():
    labels = [f'View {k + 1}\n{n}' for k, n in enumerate(VIEW_NAMES)]
    grays = [view_crop(MV / 'inputs' / f'view{k}_gray.png') for k in range(1, 7)]
    make_view_grid('multiview_inputs_figure.png', [grays], labels, ['Gray input\nfor Gemini'])
    if (MV / 'coverage' / 'overlap_count.png').exists():
        uvs = [Image.open(MV / 'coverage' / f'view{k}_uv.png') for k in range(1, 7)]
        # No single camera sees all 6 views' worth, so the top of the last column shows the count on the model
        overlap_render = OUT / 'renders' / 'mv_overlap_045.png'
        on_model = Image.open(overlap_render).crop((130, 193, 790, 853)) if overlap_render.exists() else None
        make_view_grid('uv_coverage_figure.png', [grays + [on_model], uvs + [Image.open(MV / 'coverage' / 'overlap_count.png')]],
                       labels + ['All 6 views\n(how many see it)'], ['Camera view', 'UV pieces this\nview sees clearly\n(white)'],
                       extra=True)
    for folder, label in [('gemini_side', 'Gemini'), ('gemini_side_aligned', 'Gemini,\nlined up')]:
        if all((MV / folder / f'view{k}.png').exists() for k in range(1, 7)):
            outputs = [view_crop(MV / folder / f'view{k}.png') for k in range(1, 7)]
            rows, side = [grays, outputs], ['Gray input', label]
            overlays = [MV / 'outline' / f'{folder}_view{k}_overlay.png' for k in range(1, 7)]
            if all(p.exists() for p in overlays):
                rows.append([view_crop(p) for p in overlays])
                side.append('Outline check\ngray = both\nblue = added\nred = left out')
            make_view_grid(f'multiview_{folder}_figure.png', rows, labels, side)
make_figure([('untextured', 'Original model\n(no texture)'),
             ('mv_overlap', 'How many of the\n6 views see each\nspot clearly')], 'overlap_figure.png', OVERLAP_LEGEND)
make_figure([('mv_standin_unlit_disagreement', 'Test: consistent\ntexture, no lighting'),
             ('mv_standin_lit_disagreement', 'Test: consistent\ntexture, with lighting'),
             ('mv_gemini_side_disagreement', 'Gemini')], 'consistency_figure.png', DE_LEGEND)
if (OUT / 'renders' / 'mv_gemini_side_combined_000.png').exists():
    make_figure([('untextured', 'Original model\n(no texture)'),
             ('mv_gemini_side_combined', 'Gemini, 6 views\ncombined'),
             ('v3_surface', 'Single view +\nquilted fur (last week)')], 'combined_figure.png')
if (OUT / 'renders' / 'mv_gemini_side_aligned_vote_000.png').exists():
    make_figure([('mv_gemini_side_combined', 'Blend\n(as above)'),
                 ('mv_gemini_side_vote', 'Majority vote'),
                 ('mv_gemini_side_aligned_combined', 'Lined up + blend'),
                 ('mv_gemini_side_aligned_vote', 'Lined up +\nmajority vote')], 'fixes_figure.png')
if (OUT / 'renders' / 'mv_gemini_side_mixed_combined_000.png').exists():
    make_figure([('mv_gemini_side_combined', 'Not lined up'),
                 ('mv_gemini_side_aligned_combined', 'All 6 views\nlined up'),
                 ('mv_gemini_side_mixed_combined', 'Front as drawn,\nother 5 lined up')], 'lineup_figure.png')
make_figure(ALL_ROWS, 'comparison_figure_all_versions.png')
make_figure(ZEBRA_ROWS, 'zebra_figure.png')
make_figure(ZEBRA_SEAM_ROWS, 'zebra_seams_figure.png')
make_figure([r for r in ALL_ROWS if r[0] == 'v3_surface'], 'row_E_figure.png')
