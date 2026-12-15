"""Step 18 (project venv): week 4 numbers and figures - filling a texture view by view (step 17).

1. The masked autoencoder (MAE) on one image, Gemini's front view, at the MAE's own 224 x 224
   size: with 75% of the patches hidden at random (how it was trained), and with the right half
   hidden (how step 17 uses it). Stable Diffusion inpainting gets the same two tasks (two tries each),
   with no depth map, so both models have the same information. Images in <model>/around/one_image/.
2. Fine detail: how much the brightness varies within a few pixels (local standard deviation,
   median over an area), in what each filler painted, as a share of the same measure on Gemini's
   front view. Measured at 224 pixels, the MAE's size, so its small image is not held against it.
   Written to <model>/around/week4_summary.json with step 17's known share per view, for the
   45-degree view set and, under 'steps_30', the 30-degree one.
   With an answer key (Spot: step 16's renders of the model's own texture), also, in the filled
   areas: the color difference to the real texture (median Delta E), the same for one flat color
   (the front view's median color) as a baseline, and the shares of white (brightness above WHITE)
   and black (below BLACK) pixels in each fill and in the real texture: Spot is white with black
   patches, a blur is gray in between.
3. Figures, in <model>/synthesis/:
   week4_one_image_figure.png - the test of 1 (Suzanne only)
   week4_steps_figure.png     - four of the views, before and after each filler (and the answer key)
   week4_renders_figure.png   - the model with each finished texture, at 0, 45, 90, 180, 270 degrees
   week4_backs_figure.png     - the back of the head in every Stable Diffusion inpainting run (Suzanne)

Run (after steps 17 and 13):  .venv/bin/python scripts/18_week4_summary.py suzanne   (or spot)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.color import rgb2lab

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import mae_model  # noqa: E402

spec = importlib.util.spec_from_file_location('step17', HERE / '17_fill_view_by_view.py')
step17 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step17)
step12, N, to8 = step17.step12, step17.N, step17.to8
SIZE, GRID = mae_model.SIZE, mae_model.GRID
FILLERS = {'mae': 'Masked\nautoencoder', 'inpaint_s0': 'Stable Diffusion\ninpainting'}     # shown in the figures
PICKED = {'suzanne': (2, 4, 6, 9), 'spot': (2, 4, 8, 10)}     # views in the steps figure: two near the front, two failures
PAD = 6
WHITE, BLACK = 0.5, 0.15                            # brightness (0-1) above which a pixel counts as white, below which black


def font(size):                                     # font() and grid() as in step 14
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


def one_image(model):
    folder = ROOT / model / 'around'
    out = folder / 'one_image'
    out.mkdir(exist_ok=True)
    box = step12.crop_box(folder, json.loads((folder / 'views.json').read_text()))
    front = Image.open(ROOT / model / step17.START[model]).convert('RGB').resize((N, N), Image.LANCZOS).crop(box)
    small = np.asarray(front.resize((SIZE, SIZE), Image.LANCZOS), np.float32) / 255
    Image.fromarray(to8(small)).save(out / 'original.png')
    random = np.zeros(GRID * GRID, bool)
    random[np.random.default_rng(0).permutation(GRID * GRID)[:GRID * GRID * 3 // 4]] = True      # 75%
    half = np.zeros((GRID, GRID), bool)
    half[:, GRID // 2:] = True
    models = {name: mae_model.load(kind) for name, kind in (('mae', 'pixel'), ('mae_gan', 'gan'))}
    tasks = {'random': random.reshape(GRID, GRID), 'half': half}
    for name, hidden in tasks.items():
        big = np.kron(hidden, np.ones((SIZE // GRID,) * 2, bool))[..., None]
        Image.fromarray(to8(np.where(big, 0.5, small))).save(out / f'{name}_hidden.png')
        for m, net in models.items():
            Image.fromarray(to8(net.predict(small, hidden))).save(out / f'{name}_{m}.png')
    todo = [(name, s) for name in tasks for s in (0, 1) if not (out / f'{name}_inpaint_s{s}.png').exists()]
    if todo:
        pipe = step17.inpaint_pipeline()
        prompt, negative = step17.inpaint_prompt(model, 'front')
        image = front.resize((step12.SIZE,) * 2, Image.LANCZOS)
        for name, seed in todo:
            # The same hidden patches as the MAE's, at Stable Diffusion's 512 pixels
            mask = Image.fromarray(np.kron(tasks[name], np.ones((SIZE // GRID,) * 2, np.uint8)) * 255).resize(image.size, Image.NEAREST)
            # Scale 0 switches the depth ControlNet off: like the MAE, the model only sees the visible patches
            img = pipe(prompt, negative_prompt=negative, image=image, mask_image=mask, control_image=Image.new('RGB', image.size),
                       controlnet_conditioning_scale=0.0, strength=1.0, num_inference_steps=step12.STEPS,
                       guidance_scale=step12.GUIDANCE, generator=torch.Generator('cpu').manual_seed(seed)).images[0]
            Image.composite(img, image, mask).save(out / f'{name}_inpaint_s{seed}.png')
    # One row per way of hiding, one column per model
    rows = [['original', f'{name}_hidden', f'{name}_mae', f'{name}_inpaint_s0', f'{name}_inpaint_s1'] for name in tasks]
    grid([[Image.open(out / f'{t}.png') for t in row] for row in rows],
         ["Gemini's front view", 'Given to the model\n(gray = hidden)', 'Masked autoencoder', 'Stable Diffusion\ninpainting',
          'Stable Diffusion\ninpainting, second try'],
         ['75% hidden\nat random\n(how the masked\nautoencoder\nwas trained)', 'Right half\nhidden'],
         ROOT / model / 'synthesis' / 'week4_one_image_figure.png', tile=250, label_w=190, head_h=64)


def detail(img):
    # Fine detail per pixel: standard deviation of the brightness within about 3 pixels
    lum = (img * [0.299, 0.587, 0.114]).sum(-1)
    mean = ndimage.gaussian_filter(lum, 1.0)
    return np.sqrt(np.maximum(ndimage.gaussian_filter(lum ** 2, 1.0) - mean ** 2, 0))


brightness = lambda img: (img * [0.299, 0.587, 0.114]).sum(-1)
delta_e = lambda a, b: np.linalg.norm(rgb2lab(a) - rgb2lab(b), axis=-1)            # CIE 1976, per pixel


def shares(imgs, filled):
    b = np.concatenate([brightness(imgs[k])[f] for k, f in filled.items()])
    return {'white_share': float((b > WHITE).mean()), 'black_share': float((b < BLACK).mean())}


def numbers(model, view_set='around'):
    folder = ROOT / model / view_set
    views = json.loads((folder / 'views.json').read_text())
    box = step12.crop_box(folder, views)
    small = lambda path, how=Image.LANCZOS: np.asarray(Image.open(path).convert('RGB').resize((N, N)).crop(box)
                                                       .resize((SIZE, SIZE), how), np.float32) / 255
    inside = np.asarray(Image.open(folder / 'inputs' / 'view1_mask.png').crop(box).resize((SIZE, SIZE), Image.BOX))[..., 3] == 255
    sets = sorted(p.parent.name for p in folder.glob('*/stats.json'))
    front_img = small(folder / sets[0] / 'view1.png')
    front = float(np.median(detail(front_img)[ndimage.binary_erosion(inside, iterations=2)]))
    summary = {'front_detail': front, 'fillers': {}}
    # The filled areas are the same for every filler: which surface is known depends only on the views
    filled = {v['view']: ndimage.binary_erosion(small(folder / sets[0] / f'unknown{v["view"]}.png', Image.BOX)[..., 0] == 1,
                                                iterations=2) for v in views[1:]}
    truth = {k: small(folder / 'inputs' / f'view{k}_own.png') for k in filled} \
        if (folder / 'inputs' / 'view2_own.png').exists() else None
    if truth:
        flat = np.median(front_img[ndimage.binary_erosion(inside, iterations=2)], 0)      # one color for everything
        summary['answer_key'] = {
            'flat_color_delta_e': float(np.median(np.concatenate([delta_e(np.broadcast_to(flat, truth[k].shape), truth[k])[f]
                                                                  for k, f in filled.items()]))),
            **shares(truth, filled)}
        print(f'{view_set} answer key: the filled areas are {summary["answer_key"]["white_share"]:.0%} white and '
              f'{summary["answer_key"]["black_share"]:.0%} black; '
              f'one flat color is off by Delta E {summary["answer_key"]["flat_color_delta_e"]:.1f}')
    for name in sets:
        imgs = {k: small(folder / name / f'view{k}.png') for k in filled}
        values = np.concatenate([detail(imgs[k])[f] for k, f in filled.items()])
        stats = json.loads((folder / name / 'stats.json').read_text())
        summary['fillers'][name] = {'detail': float(np.median(values)),
                                    'detail_vs_front': float(np.median(values) / front),
                                    'known': {s['name']: s['known'] for s in stats['views'][1:]},
                                    'surface_painted': stats['views'][-1]['surface_painted']}
        line = f'{view_set} {name}: fine detail in the filled areas = {np.median(values) / front:.0%} of the front view\'s'
        if truth:
            errors = {v['name']: delta_e(imgs[v['view']], truth[v['view']])[filled[v['view']]] for v in views[1:]}
            summary['fillers'][name].update({
                'delta_e': float(np.median(np.concatenate(list(errors.values())))),
                'delta_e_per_view': {view: float(np.median(e)) for view, e in errors.items()},
                **shares(imgs, filled)})
            line += (f'; Delta E to the real texture {summary["fillers"][name]["delta_e"]:.1f}; '
                     f'white {summary["fillers"][name]["white_share"]:.0%}, black {summary["fillers"][name]["black_share"]:.0%}')
        print(line)
    return summary


def figures(model, summary):
    folder, syn = ROOT / model / 'around', ROOT / model / 'synthesis'
    views = {v['view']: v for v in json.loads((folder / 'views.json').read_text())}
    box = step12.crop_box(folder, list(views.values()))
    shown = [f for f in FILLERS if (folder / f / 'stats.json').exists()]
    known = summary['fillers'][shown[0]]['known']
    picked = PICKED[model]
    # Before and after for each filler (the known part differs: it holds that filler's own earlier fills)
    rows = [[Image.open(folder / f / f'{kind}{k}.png').crop(box) for k in picked] for f in shown for kind in ('known', 'view')]
    labels = [f'{FILLERS[f]}:\n{when}' for f in shown for when in ('before\n(gray = unknown)', 'after')]
    key = 'answer_key' in summary
    if key:
        rows.append([Image.open(folder / 'inputs' / f'view{k}_own.png').crop(box) for k in picked])
        labels.append('Real texture\n(answer key)')
    grid(rows, [f'View {k}: {views[k]["name"]}\n{known[views[k]["name"]]:.0%} known' for k in picked], labels,
         syn / 'week4_steps_figure.png', tile=250, label_w=200, head_h=64)

    angles = (0, 45, 90, 180, 270)
    render = lambda n, angle: Image.open(syn / 'renders' / f'{n}_{angle:03d}.png').crop((150, 150, 874, 874))
    done = lambda names: [(n, t) for n, t in names if (syn / 'renders' / f'{n}_000.png').exists()]
    start = 'Real front view\nalone' if key else "Gemini's front view\nalone"
    compare = [('around_inpaint_s1', 'Filled by:\nStable Diffusion\ninpainting,\nsecond try'),
               ('own_texture', 'Real texture\n(answer key)')] if key else \
        [('mv_gemini_normal_combined', 'To compare: Gemini,\n6 separate views\n(normal map)')]
    names = done([('around_start', start)] + [(f'around_{f}', f'Filled by:\n{FILLERS[f]}') for f in shown] + compare)
    grid([[render(n, a) for a in angles] for n, _ in names], [f'{a}°' for a in angles], [t for _, t in names],
         syn / 'week4_renders_figure.png', tile=240, label_w=210)
    if key:
        return
    # The back of the head in every Stable Diffusion inpainting run
    runs = done([('around_inpaint_s0', '45° steps'), ('around_inpaint_s1', '45° steps,\nsecond try'),
                 ('around30_inpaint_s0', '30° steps'), ('around30_inpaint_s1', '30° steps,\nsecond try'),
                 ('around_inpaint_ref_s0', '45° steps, front view\nshown as a reference')])
    grid([[render(n, 180) for n, _ in runs]], [t for _, t in runs], [''], syn / 'week4_backs_figure.png',
         tile=250, label_w=0, head_h=64)


if __name__ == '__main__':
    model = sys.argv[1] if len(sys.argv) > 1 else 'suzanne'
    if model == 'suzanne':                          # the single-image test, on Gemini's front view
        one_image(model)
    summary = numbers(model)
    if (ROOT / model / 'around30').exists():
        summary['steps_30'] = numbers(model, 'around30')['fillers']
    (ROOT / model / 'around' / 'week4_summary.json').write_text(json.dumps(summary, indent=2))
    figures(model, summary)
    print('STEP18 OK')
