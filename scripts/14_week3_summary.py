"""Step 14 (project venv): week 3 numbers and figures.

For each model, scores every set of generated views (sd_<control>_s<seed> from step 12, sd_inorder_s<seed> from step 15, and
gemini_* sets) and writes:
  <model>/multiview/outline/week3_iou.json     - outline match (IoU) of every image. The outline is
      found by rembg's u2net background-removal network: Stable Diffusion paints shaded photo
      backgrounds that step 9's color-based fill can't follow. On Gemini's week 2 images, u2net
      gives the same IoU as step 9 within 1 point per view.
  <model>/multiview/results/week3_summary.json - per control type: outline match averaged over the
      6 views, and agreement where views overlap (median Delta E and hue difference, from step 8);
      for Stable Diffusion, the mean over seeds and the lowest and highest seed
  <model>/synthesis/week3_views_figure.png    - each control type's 6 views (seed 0, not picked; Stable Diffusion only)
  <model>/synthesis/week3_renders_figure.png  - the model with each blended texture, at 4 angles
  suzanne/synthesis/week3_maps_figure.png     - the shape maps for the front view (contours: occluding in
      black, the lines suggestive contours add in red)
  report/week3_key_figure.png                 - Gemini, ControlNet depth and painting in order on both models
  suzanne/synthesis/week3_gemini_maps_figure.png  - Gemini's 6 views from the gray render and from the gray render
      with contours, with step 9's outline check
  suzanne/synthesis/week3_gemini_normal_depth_figure.png - the same for the normal map and the depth map, with
      u2net's outline check (Gemini drew floor shadows here, which step 9 counts as the toy). The depth run
      stopped after 4 views, so views 5 and 6 are blank
  suzanne/synthesis/week3_gemini_maps_renders.png - the blended texture of each complete set, at 0, 45, 90, 180, 270 degrees

Run (after steps 12, 8 and 13):  .venv/bin/python scripts/14_week3_summary.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
CONTROLS = ['gray', 'canny', 'lines', 'depth', 'normal', 'depth+lines', 'inorder']
GEMINI = {'gemini_side': ('gray', 'gray render (weeks 4–6)'), 'gemini_lines': ('gray_lines', 'gray + contour lines'),
          'gemini_depth': ('depth', 'depth map'), 'gemini_normal': ('normal', 'normal map')}   # input file, label
LABELS = {'gemini_side': 'Gemini\n(gray input)', 'gemini_lines': 'Gemini\n(gray + contours)',
          'gemini_depth': 'Gemini\n(depth map)', 'gemini_normal': 'Gemini\n(normal map)',
          'sd_gray': 'Stable Diffusion,\nno shape map\n(starts from the\ngray render)',
          'sd_canny': 'ControlNet given\nedges found in the\ngray render (Canny)',
          'sd_lines': 'ControlNet given\ncontour lines\n(occluding +\nsuggestive)',
          'sd_depth': 'ControlNet given\nthe depth map', 'sd_normal': 'ControlNet given\nthe normal map',
          'sd_depth+lines': 'ControlNet given\nthe depth map and\ncontour lines',
          'sd_inorder': 'ControlNet given\nthe depth map,\nviews painted in\norder (each keeps\nearlier paint)'}
CROP = (152, 152, 872, 872)
PAD = 6


def font(size):
    for path in ['/System/Library/Fonts/Supplemental/Arial.ttf', '/System/Library/Fonts/Helvetica.ttc']:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def grid(rows, top_labels, side_labels, path, tile=220, label_w=230, head_h=60):
    fig = Image.new('RGB', (label_w + len(top_labels) * (tile + PAD), head_h + len(rows) * (tile + PAD)), 'white')
    draw = ImageDraw.Draw(fig)
    for c, text in enumerate(top_labels):
        draw.multiline_text((label_w + c * (tile + PAD) + tile // 2, head_h // 2), text, fill='black',
                            font=font(18), anchor='mm', align='center')
    for r, (ims, text) in enumerate(zip(rows, side_labels)):
        y = head_h + r * (tile + PAD)
        draw.multiline_text((10, y + tile // 2), text, fill='black', font=font(18), anchor='lm', spacing=5)
        for c, im in enumerate(ims):
            if im is not None:
                fig.paste(im.convert('RGB').resize((tile, tile), Image.LANCZOS), (label_w + c * (tile + PAD), y))
    fig.save(path)
    print('saved', path.relative_to(ROOT), fig.size)


def overlay(ref, gen):
    # gray = both agree, red = model area the image left out, blue = area it added (as in step 9)
    o = np.full(ref.shape + (3,), 0.12)
    o[ref & gen], o[ref & ~gen], o[~ref & gen] = 0.62, (0.90, 0.25, 0.22), (0.25, 0.50, 0.95)
    return Image.fromarray((o * 255).astype(np.uint8))


def score_outlines(mv, folders):
    # IoU of the u2net outline against Blender's exact outline, cached per image.
    # Gemini sets also get an overlay image (outline/<set>_view<k>_u2net_overlay.png).
    from rembg import new_session, remove
    path = mv / 'outline' / 'week3_iou.json'
    path.parent.mkdir(exist_ok=True)
    scores = json.loads(path.read_text()) if path.exists() else {}
    session = None
    for f in folders:
        for k in range(1, 7):
            key, img = f'{f}_view{k}', mv / f / f'view{k}.png'
            over = mv / 'outline' / f'{key}_u2net_overlay.png'
            if not img.exists() or (key in scores and scores[key]['mtime'] == img.stat().st_mtime
                                    and (over.exists() or not f.startswith('gemini'))):
                continue
            session = session or new_session('u2net')
            gen = remove(Image.open(img).convert('RGB'), session=session, only_mask=True)
            gen = np.asarray(gen.resize((1024, 1024))) > 127
            ref = np.asarray(Image.open(mv / 'inputs' / f'view{k}_mask.png'))[..., 3] > 127
            scores[key] = {'iou': float((gen & ref).sum() / (gen | ref).sum()), 'mtime': img.stat().st_mtime}
            if f.startswith('gemini'):
                overlay(ref, gen).save(over)
    path.write_text(json.dumps(scores, indent=2))
    return scores


def summarize(model):
    mv = ROOT / model / 'multiview'
    sets = sorted(d.name for d in mv.iterdir() if d.is_dir() and (d.name in GEMINI or d.name.startswith('sd_'))
                  and d.name not in ('gemini_side_aligned', 'gemini_side_mixed', 'sd_maps')
                  and (mv / 'results' / d.name / 'stats.json').exists())
    outline = score_outlines(mv, sets + [f for f in GEMINI if f not in sets and (mv / f).is_dir()])
    stats = lambda f: json.loads((mv / 'results' / f / 'stats.json').read_text())
    iou = lambda f: float(np.mean([outline[f'{f}_view{k}']['iou'] for k in range(1, 7)]))
    out = {}
    for f in GEMINI:
        if (mv / 'results' / f / 'stats.json').exists() and f'{f}_view1' in outline:
            s = stats(f)
            out[f] = {'iou': iou(f), 'iou_per_view': [outline[f'{f}_view{k}']['iou'] for k in range(1, 7)],
                      'delta_e': s['median_delta_e'], 'hue': s['median_hue_difference_deg']}
    for c in CONTROLS:
        folders = sorted(d.name for d in mv.glob(f'sd_{c}_s*') if (mv / 'results' / d.name / 'stats.json').exists())
        if not folders:
            continue
        per = {'iou': [iou(f) for f in folders], 'delta_e': [stats(f)['median_delta_e'] for f in folders],
               'hue': [stats(f)['median_hue_difference_deg'] for f in folders]}
        out[f'sd_{c}'] = {'seeds': len(folders), **{k: float(np.mean(v)) for k, v in per.items()},
                          **{f'{k}_range': [float(min(v)), float(max(v))] for k, v in per.items()},
                          'iou_per_view': [float(np.mean([outline[f'{f}_view{k}']['iou'] for f in folders]))
                                           for k in range(1, 7)]}
    for f in ['standin_unlit', 'standin_lit']:
        s = stats(f)
        out[f] = {'delta_e': s['median_delta_e'], 'hue': s['median_hue_difference_deg']}
    (mv / 'results' / 'week3_summary.json').write_text(json.dumps(out, indent=2))
    print(model)
    for k, v in out.items():
        rng = f" (seeds {v['iou_range'][0]:.0%}-{v['iou_range'][1]:.0%})" if 'iou_range' in v else ''
        print(f"  {k:16s} IoU {v.get('iou', float('nan')):5.1%}{rng}  Delta E {v['delta_e']:5.1f}  hue {v['hue']:4.1f}")
    return out


def figures(model, summary):
    mv, syn = ROOT / model / 'multiview', ROOT / model / 'synthesis'
    views = json.loads((mv / 'views.json').read_text())
    tops = [f'View {v["view"]}\n{v["name"]}' for v in views]
    sets = [f for f in GEMINI if f in summary] + \
           [f'sd_{c}' for c in CONTROLS if f'sd_{c}' in summary]
    folder = lambda s: s if s.startswith('gemini') else f'{s}_s0'
    # Stable Diffusion and ControlNet only: Gemini's views have their own figures (gemini_maps_figure)
    generated = [s for s in sets if s.startswith('sd_')]
    rows = [[Image.open(mv / 'inputs' / f'view{k}_gray.png').crop(CROP) for k in range(1, 7)]]
    rows += [[Image.open(mv / folder(s) / f'view{k}.png').crop(CROP) for k in range(1, 7)] for s in generated]
    grid(rows, tops, ['The model\n(gray render)'] + [LABELS[s] for s in generated], syn / 'week3_views_figure.png',
         tile=200, label_w=250)

    renders = syn / 'renders'
    first = ['untextured'] + (['own_texture'] if (renders / 'own_texture_000.png').exists() else [])
    keys = first + [f'mv_{folder(s)}_combined' for s in sets]
    labels = ['Untextured', "Spot's own\ntexture"][:len(first)] + [LABELS[s] for s in sets]
    rows = [[Image.open(renders / f'{k}_{a:03d}.png').crop((150, 150, 874, 874)) for a in (0, 45, 90, 180)]
            for k in keys]
    grid(rows, ['0°', '45°', '90°', '180°'], labels, syn / 'week3_renders_figure.png', tile=240, label_w=250)


def contours_in_color(inp, k):
    # One drawing with both kinds of contour: occluding in black, the lines suggestive contours add in red
    # (lines drawn 3 pixels wide, so they stay visible when the figure is shrunk)
    ink = lambda n: 1 - np.asarray(Image.open(inp / f'view{k}_{n}.png').convert('L').filter(ImageFilter.MinFilter(3)),
                                   np.float32)[..., None] / 255
    occluding, both = ink('outline_only'), ink('lines')
    near = np.asarray(Image.fromarray((occluding[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)))[..., None] > 50
    suggestive = np.where(near, 0, both)              # lines on top of an occluding line are not counted twice
    out = 1 - suggestive * (1 - np.array([0.85, 0.1, 0.1], np.float32))
    out = out * (1 - occluding)
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def maps_figure():
    inp = ROOT / 'suzanne' / 'multiview' / 'inputs'
    tiles = [Image.open(inp / 'view1_gray.png'), contours_in_color(inp, 1),
             Image.open(inp / 'view1_depth.png'), Image.open(inp / 'view1_normal.png')]
    grid([[t.crop(CROP) for t in tiles]],
         ['Gray render\n(given to Gemini)', 'Occluding contours (black)\n+ suggestive contours (red)', 'Depth map', 'Normal map'],
         [''], ROOT / 'suzanne' / 'synthesis' / 'week3_maps_figure.png', tile=300, label_w=0, head_h=70)


def gemini_maps_figure(sets, name, scorer='step9'):
    # Gemini given each kind of input: the input, Gemini's views and an outline check: step 9's (the week 2
    # method) or u2net's, which ignores floor shadows that Gemini draws. Views Gemini wasn't run on are left blank.
    mv, syn = ROOT / 'suzanne' / 'multiview', ROOT / 'suzanne' / 'synthesis'
    outline = json.loads((mv / 'outline' / ('outline.json' if scorer == 'step9' else 'week3_iou.json')).read_text())
    suffix = '_overlay.png' if scorer == 'step9' else '_u2net_overlay.png'
    views = json.loads((mv / 'views.json').read_text())
    rows, side = [], []
    for f in sets:
        inp, label = GEMINI[f]
        done = [k for k in range(1, 7) if (mv / f / f'view{k}.png').exists()]
        checks = []
        for k in done:
            im = Image.open(mv / 'outline' / f'{f}_view{k}{suffix}').convert('RGB').crop(CROP)
            ImageDraw.Draw(im).text((20, 16), f'{outline[f"{f}_view{k}"]["iou"]:.0%}', fill='white', font=font(64))
            checks.append(im)
        blank = [None] * (6 - len(done))
        rows += [[Image.open(mv / 'inputs' / f'view{k}_{inp}.png').crop(CROP) for k in done] + blank,
                 [Image.open(mv / f / f'view{k}.png').resize((1024, 1024)).crop(CROP) for k in done] + blank,
                 checks + blank]
        side += [f'Input:\n{label}', 'Gemini', 'Outline match\nblue = added\nred = left out']
    grid(rows, [f'View {v["view"]}\n{v["name"]}' for v in views], side, syn / name, tile=200)


def gemini_renders_figure():
    # The blended texture of every Gemini set with all 6 views, at five angles
    syn = ROOT / 'suzanne' / 'synthesis'
    sets = [f for f in GEMINI if (syn / 'renders' / f'mv_{f}_combined_000.png').exists()]
    angles = (0, 45, 90, 180, 270)
    rows = [[Image.open(syn / 'renders' / f'mv_{f}_combined_{a:03d}.png').crop((150, 150, 874, 874)) for a in angles]
            for f in sets]
    grid(rows, [f'{a}°' for a in angles], [f'Gemini:\n{GEMINI[f][1]}' for f in sets],
         syn / 'week3_gemini_maps_renders.png', tile=240)


def key_figure():
    # The three approaches side by side on both models, small enough for one slide
    rows = [('suzanne', 'mv_gemini_side_combined', 'Suzanne:\nGemini'), ('suzanne', 'mv_sd_depth_s0_combined', 'Suzanne:\nControlNet depth'),
            ('suzanne', 'mv_sd_inorder_s0_combined', 'Suzanne:\npainted in order'), ('spot', 'own_texture', "Spot:\nits own texture"),
            ('spot', 'mv_sd_depth_s0_combined', 'Spot:\nControlNet depth'), ('spot', 'mv_sd_inorder_s0_combined', 'Spot:\npainted in order')]
    ims = [[Image.open(ROOT / m / 'synthesis' / 'renders' / f'{k}_{a:03d}.png').crop((150, 150, 874, 874))
            for a in (0, 45, 90, 180)] for m, k, _ in rows]
    grid(ims, ['0°', '45°', '90°', '180°'], [t for _, _, t in rows], ROOT / 'report' / 'week3_key_figure.png',
         tile=220, label_w=200)


all_summaries = {m: summarize(m) for m in ['suzanne', 'spot']}
for m, s in all_summaries.items():
    figures(m, s)
maps_figure()
gemini_maps_figure(['gemini_side', 'gemini_lines'], 'week3_gemini_maps_figure.png')
gemini_maps_figure(['gemini_normal', 'gemini_depth'], 'week3_gemini_normal_depth_figure.png', scorer='u2net')
gemini_renders_figure()
key_figure()
print('STEP14 OK')
