"""Builds report.html: a project header, then one section per week (newest first).

The first update (weeks 2-4) is the page published on Oct 20 (week1_recovered.html, images included).
The later ones are assembled from the current figures and numbers, so re-running it picks up new results.

Run:  python3 report/build_report.py
"""
import base64
import io
import json
import re
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SYN = ROOT / 'suzanne' / 'synthesis'
MV = ROOT / 'suzanne' / 'multiview'


def img(path, crop=None, width=None):
    im = Image.open(path).convert('RGB')
    if crop:
        im = im.crop(crop)
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=85)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


pct = lambda x: f'{x * 100:.0f}%'

# --- Week 1: the published page, reshaped into a section ------------------------------------
w1 = (HERE / 'week1_recovered.html').read_text()
head = w1[:w1.index('</style>')]
main = w1[w1.index('<main class="page">') + len('<main class="page">'):w1.index('</main>')]

old_header = main[main.index('<header class="col"'):main.index('</header>') + len('</header>')]
intro = re.sub(r'\s*<span class="eyebrow">.*?</span>\s*<h1>.*?</h1>', '', old_header, flags=re.S)
intro = intro.replace('<header class="col" style="display:grid; gap:14px">',
                      '<section class="col week-head">\n  <span class="eyebrow">Weeks 2–4 · Oct 19–20</span>\n'
                      '  <h2 class="week-title">Filling the side the camera never saw</h2>').replace('</header>', '</section>')
main = main.replace(old_header, intro)

files_start = main.index('<section>\n  <h2>Files and how to re-run</h2>')
files_end = main.index('</section>', files_start) + len('</section>')
old_rows = re.findall(r'<tr><td>.*?</tr>', main[files_start:files_end], flags=re.S)
main = main[:files_start] + main[files_end:]
main = main.replace('<h2>For Tuesday</h2>', '<h2>Planned next steps (Oct 20)</h2>')

# --- Week 2 numbers ---------------------------------------------------------------------------
cov = load(MV / 'coverage' / 'coverage.json')
lit = load(MV / 'results' / 'standin_lit' / 'stats.json')
gem = load(MV / 'results' / 'gemini_side' / 'stats.json')
outline = load(MV / 'outline' / 'outline.json')
views = load(MV / 'views.json')

view_rows = ''.join(
    f'<tr><td>View {v["view"]}</td><td>{v["name"]}</td><td class="mono">{pct(cov["per_view"][v["name"]])}</td></tr>'
    for v in views)

ious = {v['view']: outline[f'gemini_side_view{v["view"]}']['iou'] for v in views}
iou_rows = ''.join(f'<tr><td>View {v["view"]}</td><td>{v["name"]}</td><td class="mono">{pct(ious[v["view"]])}</td></tr>' for v in views)
fur, zebra = outline['fur_front'], outline['zebra_front']
v4 = outline['gemini_side_view4']
v4_scale = ((v4['model_px'] - v4['left_out_px'] + v4['added_px']) / v4['model_px']) ** 0.5   # Gemini's size vs the model's
good = sorted(i for i in ious.values() if i >= 0.75)
combined = (f'<figure><img src="{img(SYN / "combined_figure.png", width=1600)}" alt="Suzanne at four angles: untextured, with the 6 Gemini views combined into one texture, and the result from weeks 2–4. The combined texture has brown fur all around and a face only on the front, with a pale patch behind the ear at 90 degrees."><figcaption>The 6 views blended into one texture, each weighted by how clearly it saw each spot. The head is brown fur all around, with the face only on the front. The pale patch behind the ear at 90° is a spot hidden behind the ear in all 6 views; spots no view sees ({pct(gem["share_unseen"])} of the surface) are filled with plain gray.</figcaption></figure>'
            if (SYN / 'combined_figure.png').exists() else '')

gem_al = load(MV / 'results' / 'gemini_side_aligned' / 'stats.json')
al = {v['view']: outline[f'gemini_side_aligned_view{v["view"]}'] for v in views}
align_rows = ''.join(
    f'<tr><td>View {v["view"]}</td><td>{v["name"]}</td><td class="mono">{pct(ious[v["view"]])}</td>'
    f'<td class="mono">{pct(al[v["view"]]["iou"])}</td><td class="mono">{al[v["view"]]["scale"]:.2f}</td></tr>' for v in views)
gem_mx = load(MV / 'results' / 'gemini_side_mixed' / 'stats.json')
mixed_rows = ''.join(
    f'<tr><td>{name}</td><td class="mono">{st["median_delta_e"]:.1f}</td><td class="mono">{st["median_hue_difference_deg"]:.1f}°</td></tr>'
    for name, st in [('Not lined up', gem), ('All 6 lined up', gem_al), ('Front as drawn, other 5 lined up', gem_mx)])
pair = lambda st, p: st['pairs'][p]['median_delta_e']
# Pairs without the front view: which one lining up helped most and hurt most
change = {p: pair(gem_mx, p) - pair(gem, p) for p in gem['pairs'] if '1' not in p.split('-')}
helped, hurt = min(change, key=change.get), max(change, key=change.get)
views_of = lambda p: 'views {} and {}'.format(*p.split('-'))

week2 = f'''
<section class="col week-head" id="week2">
  <span class="eyebrow">Weeks 4–6 · Oct 31</span>
  <h2 class="week-title">Six views of Suzanne</h2>
  <p class="lede">This week's experiment: give Gemini six views of Suzanne, one at a time, and check whether the six textures agree where the views overlap and whether together they make one consistent 3D texture.</p>
</section>

<section>
  <div class="takeaways">
    <div class="take"><span class="num">6 of 6</span><p>views show the correct side of the head, with the face only where the camera can see it, once the prompt says which side is visible.</p></div>
    <div class="take"><span class="num">{gem["median_hue_difference_deg"]:.1f}° vs {lit["median_hue_difference_deg"]:.1f}°</span><p>median hue difference where Gemini's views overlap, against a perfectly consistent texture under the same lighting. The views mostly agree in color.</p></div>
    <div class="take"><span class="num">{pct(min(ious.values()))}–{pct(max(ious.values()))}</span><p>outline match (IoU) of the 6 views. {len(good)} views match at {pct(good[0])} or better; the front and right-side views were drawn too large.</p></div>
  </div>
</section>

<section>
  <h2>The six input views</h2>
  <p class="col">The 6 camera positions come from the coverage study of weeks 2–4: starting from the front, each one adds the most surface the others haven't seen clearly. All are at the original camera's distance, and the light moves with the camera, so every view is lit the same way. View 1 is pixel-for-pixel identical to the gray render of weeks 2–4.</p>
  <figure><img src="{img(SYN / 'multiview_inputs_figure.png', width=1600)}" alt="Six gray renders of Suzanne: front, back from below, top, right side, left side, back from above."></figure>
</section>

<section>
  <h2>Which UV pieces each view sees</h2>
  <p class="col">For each view, the parts of Suzanne's flattened UV layout that the camera sees clearly (within 60° of head-on and not blocked) are marked white. The last map counts how many views see each spot.</p>
  <figure><img src="{img(SYN / 'uv_coverage_figure.png', width=1800)}" alt="Top: the six camera views. Bottom: the UV layout for each view, with the parts it sees clearly in white, and in the last column a count of how many views see each spot, on the model and on the layout."><figcaption>White = seen clearly by that view; black = not; gray = space between UV pieces. In the last column, on the model (top, seen at 45°) and on the UV layout (bottom): red = no view, white = one view, darker blue = more views.</figcaption></figure>
  <div class="split">
    <div class="files"><table><thead><tr><th>View</th><th>Position</th><th>Surface seen clearly</th></tr></thead><tbody>{view_rows}
      <tr><td>All 6</td><td>seen by at least one</td><td class="mono">{pct(cov["seen_by_at_least_one"])}</td></tr>
      <tr><td>All 6</td><td>seen by two or more</td><td class="mono">{pct(cov["seen_by_two_or_more"])}</td></tr></tbody></table></div>
    <p class="muted">The views were chosen to cover as much as possible, so they overlap little. The largest shared areas are between the top and back-from-above views ({pct(cov['pairs_both_see']['3-6'])} of the surface) and between the back-from-below and right-side views ({pct(cov['pairs_both_see']['2-4'])}); the rest are thin bands where neighboring views meet. Only these shared areas can show whether Gemini's views agree.</p>
  </div>
  <figure><img src="{img(SYN / 'overlap_figure.png', width=1600)}" alt="Suzanne at four angles colored by how many of the six views see each spot clearly."><figcaption>The same count on the model. Red marks the {pct(1 - cov["seen_by_at_least_one"])} that no view sees clearly, mostly creases around the eyes and ears and along the jaw.</figcaption></figure>
</section>

<section>
  <h2>Gemini results</h2>
  <p class="col">Each view was painted in a new Gemini chat, so no view could copy another. Each prompt first describes which side of the head the camera sees, then asks for the same texture. For example, view 2:</p>
  <pre>This image shows the monkey head from behind and below. The round shape is the back of the head, the two ears stick out on the left and right, and the part hanging down at the bottom is the chin, seen from behind. The face is on the far side and is not visible, so do not draw eyes, a nose or a mouth. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. Don't change the background.</pre>
  <p class="col muted">View 1 (front) used only the second half, starting at "Paint a realistic texture".</p>
  <figure><img src="{img(SYN / 'multiview_gemini_side_figure.png', width=1600)}" alt="Three rows for the 6 views: gray inputs, Gemini's textured version, and an outline comparison. Every view shows the correct side; views 1 and 4 are drawn larger than the model."><figcaption>Top: gray inputs. Middle: Gemini's texture for each view. Bottom: Gemini's outline against the model's real outline (gray = both, blue = Gemini added, red = Gemini left out).</figcaption></figure>
  <ul class="col findings">
    <li><strong>Every view shows the correct side.</strong> The back and top views are brown fur, with the cream chin or brows only where they really are, and the side views show the face edge-on, pointing the correct way.</li>
    <li><strong>The views mostly agree in color.</strong> Where two views see the same spot, the median color difference is ΔE {gem["median_delta_e"]:.1f} and the median hue difference {gem["median_hue_difference_deg"]:.1f}°. A perfectly consistent texture under the same lighting gives ΔE {lit["median_delta_e"]:.1f} and {lit["median_hue_difference_deg"]:.1f}°, so the color difference is within what lighting alone causes, and the hue difference is only slightly larger.</li>
    <li><strong>Size is the main remaining error.</strong> Gemini drew the right-side view about {v4_scale:.1f} times too large (IoU {pct(ious[4])}) and the front view noticeably larger ({pct(ious[1])}), even though the prompt asks for the exact same size and position.</li>
  </ul>
  {combined}
</section>

<section>
  <h2>Does Gemini keep the outline?</h2>
  <p class="col">Gemini's image is compared with the model's exact outline from Blender. IoU is the overlap of the two shapes (100% = identical).</p>
  <div class="pair">
    <figure><img src="{img(MV / 'outline' / 'fur_front_overlay.png', crop=(160, 210, 870, 820), width=600)}" alt="Outline comparison for the fur image: a thin blue band all around the model."><figcaption><strong>Fur, IoU {pct(fur["iou"])}.</strong> Blue = area Gemini added: a thin band all around, where the fluffy fur extends past the model's surface.</figcaption></figure>
    <figure><img src="{img(MV / 'outline' / 'zebra_front_overlay.png', crop=(160, 210, 870, 820), width=600)}" alt="Outline comparison for the zebra image: almost exact match."><figcaption><strong>Zebra, IoU {pct(zebra["iou"])}.</strong> Almost exact. Red = area Gemini left out; the few red specks are dark stripes in shadow that look like the background.</figcaption></figure>
  </div>
  <p class="col">The 6 views of this week, against {pct(fur["iou"])} for the front view of weeks 2–4:</p>
  <div class="files"><table><thead><tr><th>View</th><th>Position</th><th>IoU</th></tr></thead><tbody>{iou_rows}</tbody></table></div>
  <p class="col muted">This week's front view, made from the same gray image with almost the same prompt as in weeks 2–4, came out much larger ({pct(ious[1])} vs {pct(fur["iou"])}). Gemini's results vary from run to run, so a fair test needs several runs per view.</p>
</section>

<section>
  <h2>Adjustments: lining up each view</h2>
  <p class="col">Gemini drew some views larger than the model, so their colors land on the wrong part of it. This section tests moving each image onto the model before the 6 views are combined.</p>
  <p class="col"><strong>How the blend above works.</strong> Every spot on the model has a known position in each camera's image, so its color can be read from each Gemini view. The colors are averaged, each weighted by how directly its view looks at the spot: full weight within 53° of head-on, fading to zero at 70°, and zero where the spot is hidden.</p>

  <h3>Lining up each image with the model's outline</h3>
  <p class="col">Each Gemini image is scaled and shifted until its outline overlaps the model's outline as much as possible (highest IoU): first the two outlines are given the same area and center, then scale and position are nudged while the overlap keeps improving. Only size and position change; parts Gemini drew in a different shape stay as they are.</p>
  <figure><img src="{img(SYN / 'multiview_gemini_side_aligned_figure.png', width=1600)}" alt="Three rows for the 6 views: gray inputs, Gemini's images after lining up, and the outline comparison after lining up, now mostly gray."><figcaption>Top: gray inputs. Middle: Gemini's images after lining up. Bottom: outline check after lining up (gray = both, blue = Gemini added, red = Gemini left out).</figcaption></figure>
  <div class="files"><table><thead><tr><th>View</th><th>Position</th><th>IoU before</th><th>IoU after</th><th>Scaled by</th></tr></thead><tbody>{align_rows}</tbody></table></div>
  <ul class="col findings">
    <li><strong>The outlines match much better</strong> in every view; view 4 goes from {pct(ious[4])} to {pct(al[4]["iou"])}.</li>
    <li><strong>It fixes the side but breaks the front.</strong> On the right side (90° below), the side of the chin turns cream, as in the front view, instead of the brown it got from the oversized view 4. On the front (0°), the eyes droop and a dark line appears under the mouth: the front view was larger mainly because of fluffy fur and bigger ears, not a bigger face, so shrinking it to fit the outline moved the eyes and mouth out of place.</li>
    <li><strong>Overall, the views agree slightly less after lining up</strong> (ΔE {gem["median_delta_e"]:.1f} → {gem_al["median_delta_e"]:.1f}, hue {gem["median_hue_difference_deg"]:.1f}° → {gem_al["median_hue_difference_deg"]:.1f}°). The outline shows where the edge is, not where the eyes are.</li>
  </ul>

  <h3>Keeping the front as drawn, lining up the other 5</h3>
  <p class="col">Lining up broke only the front, so this version keeps the front view as Gemini drew it and uses the lined-up images for views 2–6.</p>
  <figure><img src="{img(SYN / 'lineup_figure.png', width=1600)}" alt="Three rows of Suzanne at four angles: not lined up, all 6 lined up, and front as drawn with the other 5 lined up. The last row has the front face in place and a cream chin side."><figcaption>Rows: not lined up; all 6 lined up; front as drawn, other 5 lined up.</figcaption></figure>
  <div class="files"><table><thead><tr><th>Version</th><th>Median ΔE where views overlap</th><th>Median hue difference</th></tr></thead><tbody>{mixed_rows}</tbody></table></div>
  <ul class="col findings">
    <li><strong>The front is back and the side stays fixed.</strong> At 0° the eyes and mouth are in place again, and at 45° and 90° the side of the chin is cream. Of the three, this looks the most like one consistent toy.</li>
    <li><strong>The views still agree a little less than without lining up</strong> (ΔE {gem_mx["median_delta_e"]:.1f} vs {gem["median_delta_e"]:.1f}). The pairs with the front view are back to their old values (front and top: ΔE {pair(gem_mx, "1-3"):.1f} vs {pair(gem, "1-3"):.1f}). The rest of the gap comes from lining up the other views, which helps some pairs and hurts others: {views_of(helped)} agree better (ΔE {pair(gem, helped):.1f} → {pair(gem_mx, helped):.1f}), {views_of(hurt)} worse ({pair(gem, hurt):.1f} → {pair(gem_mx, hurt):.1f}).</li>
    <li><strong>A few dark spots remain near the brow</strong> (45° and 90°), where the shrunk side views no longer reach the edge of the model and paint background color onto it.</li>
  </ul>
</section>

<section>
  <h2>Possible next steps</h2>
  <ul class="col findings">
    <li><strong>Line up using what is inside the outline</strong> (eyes, nose, the edge of the cream face), or let each part of an image move by a different amount (a flexible warp): Gemini changes the shape, not only the size, so one scale and shift per view can't fit everything.</li>
    <li><strong>Fill the {pct(gem["share_unseen"])} that no view sees</strong> from the surrounding surface, as the fill of weeks 2–4 did for the single view.</li>
    <li><strong>Repeat with the zebra texture.</strong> Brown fur hides small mismatches; stripes have to continue from one view into the next, which is a much stricter test of consistency.</li>
    <li><strong>Compare with a model that is forced to follow the shape</strong>, such as the depth-guided SDXL from the first baseline.</li>
  </ul>
</section>
'''

# --- Week 3 -----------------------------------------------------------------------------------
w3 = {m: load(ROOT / m / 'multiview' / 'results' / 'week3_summary.json') for m in ('suzanne', 'spot')}
SPOT = ROOT / 'spot' / 'synthesis'
W3_ROWS = [('gemini_side', 'Gemini, gray input (weeks 4–6)'), ('gemini_lines', 'Gemini, gray + contours'),
           ('gemini_normal', 'Gemini, normal map only'),
           ('sd_gray', 'Stable Diffusion, no map (from the gray render)'), ('sd_canny', 'ControlNet: Canny edges'),
           ('sd_lines', 'ControlNet: contours'), ('sd_normal', 'ControlNet: normal map'),
           ('sd_depth', 'ControlNet: depth map'), ('sd_depth+lines', 'ControlNet: depth + contours'),
           ('sd_inorder', 'ControlNet depth, views painted in order')]


def w3_cells(model, key):
    r = w3[model].get(key)
    if not r:
        return '<td class="mono muted">–</td><td class="mono muted">–</td>'
    de = r['delta_e']
    return f'<td class="mono">{pct(r["iou"])}</td><td class="mono">{de:.1f}</td>' if de < 10 else \
        f'<td class="mono">{pct(r["iou"])}</td><td class="mono">{de:.0f}</td>'


w3_rows = ''.join(f'<tr><td>{label}</td>{w3_cells("suzanne", key)}{w3_cells("spot", key)}</tr>'
                  for key, label in W3_ROWS if key in w3['suzanne'] or key in w3['spot'])
w3_rows += ('<tr><td class="muted">For scale: one consistent texture, lit like the views</td><td></td>'
            f'<td class="mono muted">{w3["suzanne"]["standin_lit"]["delta_e"]:.0f}</td><td></td>'
            f'<td class="mono muted">{w3["spot"]["standin_lit"]["delta_e"]:.0f}</td></tr>')
seed_spread = max(r['iou_range'][1] - r['iou_range'][0] for m in w3.values() for r in m.values() if 'iou_range' in r)
sz, sp = w3['suzanne'], w3['spot']
SHAPE_MAPS = ('sd_lines', 'sd_normal', 'sd_depth', 'sd_depth+lines')
map_iou = [m[k]['iou'] for m in w3.values() for k in SHAPE_MAPS if k in m]
cn_de = [m[k]['delta_e'] for m in w3.values() for k in SHAPE_MAPS + ('sd_canny',) if k in m]
dep_range = sz['sd_depth']['delta_e_range']
# Gemini with contour lines, against week 2 (outline by step 9, the week 2 method)
gl = load(MV / 'results' / 'gemini_lines' / 'stats.json')
ious_l = {v['view']: outline[f'gemini_lines_view{v["view"]}']['iou'] for v in views}
mean = lambda d: sum(d.values()) / len(d)
worst = min(ious_l, key=ious_l.get)
w = outline[f'gemini_lines_view{worst}']
worst_scale = ((w['model_px'] - w['left_out_px'] + w['added_px']) / w['model_px']) ** 0.5
view_name = {v['view']: v['name'] for v in views}
better_views = sum(ious_l[k] > ious[k] + 0.02 for k in ious)
same_views = sum(abs(ious_l[k] - ious[k]) <= 0.02 for k in ious)
WORDS = ['none', 'one', 'two', 'three', 'four', 'five', 'six']
others = [q for q in gl['pairs'] if str(worst) not in q.split('-')]
worse_pairs = sum(pair(gl, q) > pair(gem, q) for q in others)
with_worst = sorted((q for q in gl['pairs'] if str(worst) in q.split('-')), key=lambda q: -pair(gl, q))[:2]
# Gemini given only a normal map, and the depth run that stopped after 4 views. Outline by u2net (step 14):
# Gemini drew floor shadows here, which step 9's color-based check counts as part of the toy
u2 = load(MV / 'outline' / 'week3_iou.json')
u2_ious = lambda f: {v['view']: u2[f'{f}_view{v["view"]}']['iou'] for v in views if f'{f}_view{v["view"]}' in u2}
ious_n, ious_d = u2_ious('gemini_normal'), u2_ious('gemini_depth')
ious_s2, ious_l2 = u2_ious('gemini_side'), u2_ious('gemini_lines')       # the same check on the earlier sets
check_gap = max(abs(u2[f'{f}_view{k}']['iou'] - outline[f'{f}_view{k}']['iou'])
                for f in ('gemini_side', 'gemini_lines') for k in ious)
gn = load(MV / 'results' / 'gemini_normal' / 'stats.json')
big_n = sorted(ious_n, key=ious_n.get)[:2]                                  # the two views drawn too large
worse_n = [q for q in gn['pairs'] if pair(gn, q) > pair(gem, q) + 5]       # clearly worse than week 2
worse_n_big = sum(any(str(k) in q.split('-') for k in big_n) for q in worse_n)
depth_first = [k for k in ious_d if k != max(ious_d)]

week3 = f'''
<section class="col week-head" id="week3">
  <span class="eyebrow">Weeks 6–8 · Nov 14–16</span>
  <h2 class="week-title">Giving the generator the shape</h2>
  <p class="lede">Gemini only sees a gray picture, so it redraws the shape. Here the shape is handed over directly, as contour lines (the professor's suggestion), normal maps and depth maps: to Gemini on Suzanne, and to ControlNet (the suggested paper) on Suzanne and a second model, Spot the cow. At the end, a new idea: a texture filled in view by view from one front image.</p>
</section>

<section>
  <div class="takeaways">
    <div class="take"><span class="num">{pct(mean(ious_l2))} / {pct(mean(ious_n))} vs {pct(mean(ious_s2))}</span><p>Gemini's outline match with contour lines drawn on the gray render / with only a normal map, against the gray render alone. Most views now fit, but the views agree less (ΔE {gl["median_delta_e"]:.1f} / {gn["median_delta_e"]:.1f} vs {gem["median_delta_e"]:.1f}).</p></div>
    <div class="take"><span class="num">{pct(sz["sd_depth"]["iou"])} vs {pct(sz["gemini_side"]["iou"])}</span><p>outline match on Suzanne when ControlNet gets the depth map, against Gemini with the gray render. Given the shape, the generator keeps it.</p></div>
    <div class="take"><span class="num">ΔE {sz["sd_depth"]["delta_e"]:.1f} vs {sz["gemini_side"]["delta_e"]:.1f}</span><p>color difference where views overlap. ControlNet's views disagree about twice as much as Gemini's: each view invents its own toy, and some put a face on the back of the head.</p></div>
    <div class="take"><span class="num">ΔE {sz["sd_inorder"]["delta_e"]:.1f}</span><p>after painting the views in order, each keeping what earlier views painted. The overlaps agree because they are copied, but the pieces don't fit together.</p></div>
  </div>
  <p class="col"><strong>Shape and consistency are separate problems.</strong> Gemini keeps one toy across views but redraws the shape; contour lines or a normal map fix the shape in most views without making the views agree; ControlNet keeps the shape but redraws the toy in every view.</p>
</section>

<section>
  <h2>Four ways to describe the shape</h2>
  <p class="col">Blender renders each map from the same 6 cameras as weeks 4–6. <strong>Occluding contours</strong> are the outline plus the edges where the surface turns away from the camera. <strong>Suggestive contours</strong> (DeCarlo et al. 2003, the professor's suggestion) add lines where the surface would turn away after a small change of viewpoint, which draws the eye sockets, nose and mouth that the outline misses. The <strong>depth map</strong> is brighter where the surface is closer; the <strong>normal map</strong>'s color is the direction each point faces.</p>
  <figure><img src="{img(SYN / 'week3_maps_figure.png', width=1400)}" alt="The front view of Suzanne as a gray render, one contour drawing (occluding contours in black, suggestive contours in red), a depth map and a normal map. The red suggestive contours add lines at the brow, nose, mouth and ears."><figcaption>The front view; each map is made for all 6 views. In the contour drawing, the red lines are what suggestive contours add to the occluding contours.</figcaption></figure>
</section>

<section>
  <h2>Gemini with contour lines</h2>
  <p class="col">The same 6 views and prompts as weeks 4–6, but the gray render now has the outline and suggestive contours drawn on it, and the prompt asks Gemini to paint every feature where the lines are. As in weeks 4–6: one new chat per view, first image kept.</p>
  <figure><img src="{img(SYN / 'week3_gemini_maps_figure.png', width=1500)}" alt="Rows for weeks 4–6 (gray render input, Gemini, outline check) and with contour lines (gray render with contour lines, Gemini, outline check). With lines, 5 of 6 outlines fit tightly; the left side view is drawn much too large."><figcaption>Top three rows: weeks 4–6. Bottom three: with contour lines. The number on each outline check is the outline match (IoU), measured as in week 2.</figcaption></figure>
  <ul class="col findings">
    <li><strong>The outline fits better in {better_views} of 6 views</strong>, stays about the same in {WORDS[same_views]} and gets worse in {WORDS[6 - better_views - same_views]}. The front goes from {pct(ious[1])} to {pct(ious_l[1])}, with only a thin edge of fur left over, and the right side from {pct(ious[4])} to {pct(ious_l[4])}. The eyes, nose and mouth land on the model's features.</li>
    <li><strong>One view is still drawn about {worst_scale:.1f} times too large:</strong> this time the {view_name[worst]} ({pct(ious_l[worst])}), in weeks 4–6 the right side. So the average only rises from {pct(mean(ious))} to {pct(mean(ious_l))}.</li>
    <li><strong>The views agree less</strong> (ΔE {gl["median_delta_e"]:.1f} vs {gem["median_delta_e"]:.1f}; hue {gl["median_hue_difference_deg"]:.1f}° vs {gem["median_hue_difference_deg"]:.1f}°). Part of this is the oversized {view_name[worst]} ({views_of(with_worst[0])}: ΔE {pair(gl, with_worst[0]):.0f}), but {worse_pairs} of the {len(others)} pairs without it agree less too. The visible case: the front and top views paint more of the brow cream, which shows as a cream patch on top of the head at 45° (renders in the next section).</li>
  </ul>
</section>

<section>
  <h2>Gemini with a normal map or a depth map</h2>
  <p class="col">Here Gemini gets only the map, not the gray render, with the prompts from weeks 4–6 plus one sentence explaining the map (normal map: the color is the direction each point faces; depth map: brighter is closer). The depth run was stopped after 4 views.</p>
  <figure><img src="{img(SYN / 'week3_gemini_normal_depth_figure.png', width=1500)}" alt="Rows for the normal map (input, Gemini, outline check) and the depth map (4 views). With the normal map most outlines fit; the left side and the back from above are drawn somewhat too large. With the depth map, the right side view is a close-up of a whole toy with a body."><figcaption>The number on each outline check is the outline match, measured here by the background-removal network (u2net), as in the ControlNet table: Gemini drew floor shadows under several of these toys, which the color-based check from weeks 4–6 counts as part of the toy. On the gray-render (weeks 4–6) and contour-line images the two checks agree within {check_gap * 100:.0f} point.</figcaption></figure>
  <ul class="col findings">
    <li><strong>The normal map fixes the outline about as well as contour lines</strong> ({pct(mean(ious_n))} vs {pct(mean(ious_l2))}; gray render {pct(mean(ious_s2))}). The right side, drawn {v4_scale:.1f} times too large in weeks 4–6, now fits ({pct(ious_n[4])}). No view is far off: the worst two, view {big_n[0]} ({view_name[big_n[0]]}, {pct(ious_n[big_n[0]])}) and view {big_n[1]} ({view_name[big_n[1]]}, {pct(ious_n[big_n[1]])}), are drawn somewhat too large, not {worst_scale:.1f} times like the worst view with contour lines.</li>
    <li><strong>The views agree better than with contour lines, but less than in weeks 4–6</strong> (ΔE {gn["median_delta_e"]:.1f} vs {gl["median_delta_e"]:.1f} and {gem["median_delta_e"]:.1f}). {'All' if worse_n_big == len(worse_n) else worse_n_big} {WORDS[len(worse_n)]} pairs that agree clearly less than in weeks 4–6 include one of those two views. The rendered texture avoids both visible errors of the contour-line run: no cream patch on top of the head, and the chin side is cream on both sides (90°, 270°).</li>
    <li><strong>The depth map:</strong> views 1–3 fit as well as or better than in weeks 4–6 ({" / ".join(pct(ious_d[k]) for k in depth_first)} vs {" / ".join(pct(ious_s2[k]) for k in depth_first)}), but for the {view_name[max(ious_d)]} Gemini drew a close-up of a whole toy with a body ({pct(ious_d[max(ious_d)])}), so the run was stopped there. Without all 6 views there is no agreement score.</li>
  </ul>
  <figure><img src="{img(SYN / 'week3_gemini_maps_renders.png', width=1400)}" alt="Suzanne at five angles with the blended texture from the gray render (weeks 4–6), contour lines and the normal map. The gray render version has a brown chin side at 90 degrees; contour lines give a cream patch on top of the head at 45 degrees and a brown chin side at 270 degrees; the normal map has a cream chin on both sides."><figcaption>The blended texture of each set with all 6 views, at five angles (90° shows the right side, 270° the left). The oversized right view from weeks 4–6 gives the chin a brown side at 90°; contour lines add a cream patch on top of the head (45°), and their oversized left view gives the chin a brown side at 270°; with the normal map the chin is cream on both sides.</figcaption></figure>
  <p class="col muted">One run per input. Gemini varies between runs (the front view scored 94% in weeks 2–4 and {pct(ious[1])} in weeks 4–6 from almost the same input), so some per-view changes may be luck; 2–3 runs per input would tell.</p>
</section>

<section>
  <h2>ControlNet: a generator that must follow the shape</h2>
  <p class="col">ControlNet (Zhang, Rao &amp; Agrawala 2023) adds one of these maps as a second input to Stable Diffusion: a trained copy of the network reads the map and steers every step, so the image has to follow it. Its images are worse than Gemini's (it is built on Stable Diffusion 1.5), but it is the opposite test condition: a generator that cannot change the shape. It is also the generator inside 3D texturing methods such as TEXTure and Text2Tex. Every map type got the same 6 views and the same prompt, which names the visible side as in weeks 4–6; back views also forbid a face.</p>
  <div class="files"><table><thead><tr><th>Method</th><th>Suzanne: outline match</th><th>Suzanne: ΔE</th><th>Spot: outline match</th><th>Spot: ΔE</th></tr></thead><tbody>{w3_rows}</tbody></table></div>
  <p class="col muted">Outline match = IoU with the model's real outline. Stable Diffusion paints shaded photo backgrounds, so the outline is found by a background-removal network (u2net), which matches the method from weeks 4–6 within 1 point on Gemini's images. ΔE = median color difference where two views see the same spot. Suzanne's depth, contour, normal and no-map rows average 2–3 random seeds; between seeds the outline match moves by at most {seed_spread * 100:.0f} points, but ΔE swings widely (depth: {dep_range[0]:.0f} to {dep_range[1]:.0f}). Other rows are one seed. Gemini on Spot is still to run.</p>
  <ul class="col findings">
    <li><strong>Any map of the whole shape works.</strong> Depth, normals and contours all reach {pct(min(map_iou))}–{pct(max(map_iou))} on both models. Canny edges, found in the gray render, miss outline parts where the model and background are similarly bright, so the generator invents shapes there ({pct(sz["sd_canny"]["iou"])} / {pct(sp["sd_canny"]["iou"])}). Without a map, Stable Diffusion redraws the toy in a new pose ({pct(sz["sd_gray"]["iou"])} / {pct(sp["sd_gray"]["iou"])}).</li>
    <li><strong>The views disagree more than Gemini's</strong> (ΔE {min(cn_de):.0f}–{max(cn_de):.0f} vs {sz["gemini_side"]["delta_e"]:.0f}; lighting alone gives {sz["standin_lit"]["delta_e"]:.0f} on Suzanne). Each view is a separate toy, with different browns, fabrics and patch positions.</li>
    <li><strong>Faces on the back.</strong> Several back and top views got a face (Suzanne's view 6 with depth and with contours), even though the prompt says it is the back and forbids a face. The map says where the surface is, not which side of the toy it is, so the network falls back on the most common photo: a toy facing the camera. Gemini, told which side it sees, did not do this.</li>
    <li><strong>No map type clearly agrees better</strong> than the others: their differences are smaller than the difference between two seeds of the same map.</li>
  </ul>
  <figure><img src="{img(SYN / 'week3_views_figure.png', width=1500)}" alt="Suzanne's 6 views from Stable Diffusion without a shape map, and from ControlNet given Canny edges, contour lines, the depth map, the normal map, depth plus contour lines, and the depth map with the views painted in order. ControlNet rows follow the outline but differ in color and pattern between views; some back views show a face."><figcaption>Seed 0 of each method, not picked. Gemini's views with each input are in the two Gemini figures above.</figcaption></figure>
</section>

<section>
  <h2>Painting the views in order</h2>
  <p class="col">The fix that 3D texturing methods use (TEXTure, Text2Tex): paint the front first, then for each next view keep what earlier views already painted and let ControlNet (depth) fill in only the rest. View 1 is painted freely; by view 6, about 80% of the model in the image is kept.</p>
  <ul class="col findings">
    <li><strong>The overlaps agree almost perfectly</strong> (ΔE {sz["sd_inorder"]["delta_e"]:.1f} on Suzanne, {sp["sd_inorder"]["delta_e"]:.1f} on Spot), but only because overlapping parts are copied, not repainted.</li>
    <li><strong>The pieces don't fit together.</strong> Views 1–3 keep at most 9% each, so they are three separate toys, and the later views mostly copy a collage of them. Suzanne's back becomes a patchwork of brown and cream; Spot's side view paints a second, larger snout onto the cheek.</li>
    <li><strong>The face on the back is still there:</strong> the view from behind and below keeps almost nothing, so it is painted freely and gets a face.</li>
    <li><strong>The outline match drops to {pct(sz["sd_inorder"]["iou"])}</strong> because the background was repainted too, and the generator added ears and bodies around the model.</li>
  </ul>
  <figure><img src="{img(HERE / 'week3_key_figure.png', width=1100)}" alt="Suzanne and Spot at four angles with three textures each. Gemini: consistent fur. ControlNet depth: a teddy-bear face on the back of Suzanne's head and a knitted front on Spot. Painted in order: a patchwork back on Suzanne and a second pink snout on Spot's cheek."><figcaption>Each set of 6 views blended into one texture (as in weeks 4–6) and rendered at four angles. ControlNet depth puts a teddy-bear face on the back of Suzanne's head (180°); painting in order gives a patchwork back and a second snout on Spot's cheek (45°). Spot's own texture is shown for reference.</figcaption></figure>
  <details>
    <summary>All map types, rendered (Suzanne, Spot) and Spot's 6 views</summary>
    <figure><img src="{img(SYN / 'week3_renders_figure.png', width=1100)}" alt="Suzanne at four angles with the blended texture of every method."></figure>
    <figure><img src="{img(SPOT / 'week3_renders_figure.png', width=1100)}" alt="Spot at four angles: untextured, its own texture, and the blended texture of every method."></figure>
    <figure><img src="{img(SPOT / 'week3_views_figure.png', width=1500)}" alt="Spot's 6 views from each method."></figure>
  </details>
</section>

<section>
  <h2>Possible next steps (Nov 14)</h2>
  <ul class="col findings">
    <li><strong>Run contour lines and the normal map 2–3 times each</strong> to tell which input is better: after one run each, their outline match differs by {'less than 1 point' if abs(mean(ious_l2) - mean(ious_n)) < 0.01 else f'{abs(mean(ious_l2) - mean(ious_n)) * 100:.0f} points'}.</li>
    <li><strong>Line up the oversized views</strong> with the scale-and-shift fix from weeks 4–6: it worked for the side view there (39% → 83%). With contour lines one view needs it; with the normal map two need a smaller fix.</li>
    <li><strong>Decide ControlNet's role:</strong> keep it as the shape-forced comparison, or drop it and focus on Gemini.</li>
    <li><strong>If painting in order is kept:</strong> repaint only inside the outline, and go around the model in small steps, as TEXTure does, so each new view continues from the one before instead of starting fresh.</li>
  </ul>
</section>
'''

# --- Week 4: one front image, filled in view by view (steps 16-18) -------------------------------
AROUND = ROOT / 'suzanne' / 'around'
w4 = load(AROUND / 'week4_summary.json')
f45, f30 = w4['fillers'], w4['steps_30']
detail = lambda run: pct(run['detail_vs_front'])
known45, known30 = f45['mae']['known'], f30['mae']['known']
sd_runs = [f45['inpaint_s0'], f45['inpaint_s1'], f30['inpaint_s0'], f30['inpaint_s1'], f45['inpaint_ref_s0']]
sd_detail = [run['detail_vs_front'] for run in sd_runs]
front_only = load(AROUND / 'mae' / 'stats.json')['views'][0]['surface_painted']
# Spot: started from its real front view, so its own texture is the answer key
SPOT_AROUND = ROOT / 'spot' / 'around'
sp4 = load(SPOT_AROUND / 'week4_summary.json')
answer, sp_f = sp4['answer_key'], sp4['fillers']
sp_sd = [sp_f['inpaint_s0'], sp_f['inpaint_s1']]
sp_known = sp_f['mae']['known']
sp_front = load(SPOT_AROUND / 'mae' / 'stats.json')['views'][0]['surface_painted']
one_dp = lambda x: f'{x:.1f}'


def sd_span(key, fmt):                              # the two Stable Diffusion tries, as one value or a range
    lo, hi = fmt(min(r[key] for r in sp_sd)), fmt(max(r[key] for r in sp_sd))
    return lo if lo == hi else f'{lo}–{hi}'

week4 = f'''
<section class="col part-head" id="view-by-view">
  <span class="eyebrow">Weeks 6–8 · Nov 16</span>
  <h2 class="part-title">One front image, filled in view by view</h2>
  <p class="lede">A new idea: start from one finished image, Gemini's front view, and go around the model in small steps. Each new view already shows part of the texture, and a model fills in the rest. The proposed filler is a masked autoencoder; Stable Diffusion inpainting is tested next to it. Tested on Suzanne, and on Spot, whose real texture is the answer key.</p>
</section>

<section>
  <div class="takeaways">
    <div class="take"><span class="num">{detail(f45["mae"])} vs {detail(f45["inpaint_s0"])}</span><p>fine detail in the filled-in areas, compared with Gemini's front view: masked autoencoder against Stable Diffusion inpainting. The masked autoencoder fills with a blur.</p></div>
    <div class="take"><span class="num">{pct(known45["front left"])} → {pct(known45["back left"])}</span><p>of the model in the picture is already painted: at the first 45° step, and at the back left view, the hardest one. With 30° steps no view drops below {pct(min(known30.values()))}.</p></div>
    <div class="take"><span class="num">0 of {len(sd_runs)}</span><p>Stable Diffusion inpainting runs paint a believable back of the head. Four draw extra eyes or a second face; the fifth an extra ear and gray stripes.</p></div>
  </div>
  <p class="col"><strong>Verdict: the view-by-view loop is a sound direction, but the masked autoencoder is the wrong model to fill with.</strong> Going around the model and painting only what is new is how the 3D texturing methods TEXTure and Text2Tex work. The filler has to invent texture, though, and a masked autoencoder predicts the average of everything that could be there, which is a blur. A model that generates images invents sharp texture, but Stable Diffusion 1.5 gets the back of Suzanne's head wrong every time. On Spot it does much better, apart from a face on the belly.</p>
  <p class="col muted">Fine detail = how much the brightness changes within a few pixels: fur has a lot, a blur almost none.</p>
</section>

<section>
  <h2>The masked autoencoder on one image</h2>
  <p class="col">A masked autoencoder (He et al. 2022) is trained by hiding 75% of an image's small patches at random and predicting them. It was built to teach a network to understand images, not to make them. Its training rewards the guess that is closest on average to every possible answer, and the average of many possible fur patterns is smooth. With scattered patches hidden, the visible neighbors pin the answer down; with a whole half hidden, nothing does. It also works only at 224 × 224 pixels and cannot be told what the object is or what shape it has.</p>
  <figure><img src="{img(SYN / 'week4_one_image_figure.png', width=1500)}" alt="Two rows. Top: Gemini's front view of the toy monkey with 75% of the patches hidden at random; the masked autoencoder returns a blurry monkey, Stable Diffusion inpainting a sharp monkey with a stitched mouth in two tries. Bottom: the right half hidden; the masked autoencoder returns a smear, Stable Diffusion inpainting a sharp face in two tries."><figcaption>Top: hidden as in its training, the masked autoencoder brings back the right layout, blurred. Stable Diffusion inpainting, a model trained to generate images, brings back a sharp monkey with its own details: a stitched mouth instead of Gemini's, different in each try. Bottom: with the right half hidden, the masked autoencoder smears, while Stable Diffusion completes the face in both tries.</figcaption></figure>
</section>

<section>
  <h2>Around the model</h2>
  <p class="col">Gemini's front view is projected onto the model and paints {pct(front_only)} of the surface. The camera then moves around the head in 45° steps (left and right in turn, then top and bottom: 10 views). In each view the texture so far is rendered, the filler paints what is still gray, and only that new paint is copied onto the texture. The masked autoencoder is shown only the model, with the background hidden too: otherwise it takes the dark background as part of the picture and paints it onto the model. After the last view, {pct(f45["mae"]["surface_painted"])} of the surface is painted.</p>
  <figure><img src="{img(SYN / 'week4_steps_figure.png', width=1200)}" alt="Four of the views (front left, left side, back left, top), before and after each filler. The masked autoencoder fills the gray areas with an almost flat beige. Stable Diffusion inpainting paints sharp brown fur on the front left and left side views, a second cartoon face on the back left view and eyes on the top view."><figcaption>Four of the 10 views. Gray is what the filler has to paint; each filler's "before" holds its own earlier fills.</figcaption></figure>
  <ul class="col findings">
    <li><strong>The masked autoencoder paints an almost flat beige in every view</strong> ({detail(f45["mae"])} of the front view's fine detail). A second version from the same authors, trained for sharper predictions, reaches {detail(f45["mae_gan"])}, and filling one ring of patches at a time {detail(f45["mae_gradual"])}: both are still a blur.</li>
    <li><strong>Stable Diffusion inpainting continues the fur well next to the front:</strong> sharp, in the right colors, with no visible border on the front left and side views.</li>
    <li><strong>Behind the head it goes wrong.</strong> The back left view, only {pct(known45["back left"])} known, gets a second face, and the top view gets a pair of eyes.</li>
  </ul>
  <figure><img src="{img(SYN / 'week4_renders_figure.png', width=1400)}" alt="Suzanne at five angles with four textures: Gemini's front view alone (the rest gray), filled by the masked autoencoder (flat gray-beige), filled by Stable Diffusion inpainting (sharp fur at the sides, patches and an eye at the back), and the texture from six separate Gemini views with the normal map (brown fur all around)."><figcaption>The model with each finished texture (90° shows the right side, 270° the left). Bottom row for comparison: the texture from 6 separate Gemini views with the normal map (above).</figcaption></figure>
</section>

<section>
  <h2>The back of the head, five tries</h2>
  <p class="col">Two changes that should help were tested: smaller steps (30°, 14 views, so every view is at least {pct(min(known30.values()))} known) and showing the front view beside the view being filled, as a reference.</p>
  <figure><img src="{img(SYN / 'week4_backs_figure.png', width=1280)}" alt="The back of Suzanne's head in five Stable Diffusion inpainting runs: 45 degree steps (two tries), 30 degree steps (two tries) and 45 degree steps with the front view as a reference. All five show patches of different colors; several show eyes or a face."><figcaption>The back of the head (180°) in all five Stable Diffusion inpainting runs.</figcaption></figure>
  <ul class="col findings">
    <li><strong>Neither change prevents it.</strong> With the reference the browns and creams stay closer to the front view's, but a second face appears again.</li>
    <li><strong>Why:</strong> each fill sees one picture at a time. Stable Diffusion's most common picture of a plush toy is one facing the camera, so where little is known it draws a face, as ControlNet did above. The left and right sides are also painted separately, so they meet at the back in different colors.</li>
    <li><strong>Limits of this test:</strong> one front image, one or two tries per setting. Fine detail measures sharpness, not whether the texture is right (the five inpainting runs range from {pct(min(sd_detail))} to {pct(max(sd_detail))}), so the back was judged by eye.</li>
  </ul>
</section>

<section>
  <h2>Spot, checked against its real texture</h2>
  <p class="col">Spot has its own texture, so the same loop can start from Spot's real front view, and everything a filler paints can be compared with the real cow. The front view paints only {pct(sp_front)} of Spot's surface (the body is behind the head); the 9 views after it are {pct(min(sp_known.values()))}–{pct(max(sp_known.values()))} known. One masked autoencoder run and two Stable Diffusion inpainting tries, with the same views, prompts and settings as on Suzanne.</p>
  <div class="takeaways">
    <div class="take"><span class="num">{pct(sp_f["mae"]["white_share"])} · {sd_span("white_share", pct)} · {pct(answer["white_share"])}</span><p>of the filled areas are white: masked autoencoder, Stable Diffusion inpainting, the real cow (black: {pct(sp_f["mae"]["black_share"])} · {sd_span("black_share", pct)} · {pct(answer["black_share"])}). The masked autoencoder paints Spot an even light gray.</p></div>
    <div class="take"><span class="num">ΔE {one_dp(sp_f["mae"]["delta_e"])} vs {sd_span("delta_e", one_dp)}</span><p>color difference to the real texture in the filled areas, masked autoencoder against Stable Diffusion inpainting (one flat color everywhere: {one_dp(answer["flat_color_delta_e"])}). Neither is close: where the black patches go on the hidden side cannot be known from the front.</p></div>
    <div class="take"><span class="num">{len(sp_sd)} of {len(sp_sd)}</span><p>Stable Diffusion tries continue the cow's white-and-black look all around, and both paint a face on the belly.</p></div>
  </div>
  <figure><img src="{img(SPOT / 'week4_steps_figure.png', width=1200)}" alt="Four views of Spot (front left, left side, back, bottom), before and after each filler, and the real texture. The masked autoencoder fills with an even light gray. Stable Diffusion inpainting paints white with black patches on the front left and left side, a lace-like patch on the rump in the back view, and a dog-like face on the belly in the bottom view."><figcaption>Four of the 10 views (first Stable Diffusion try). Gray is what the filler has to paint; each filler's "before" holds its own earlier fills. Bottom row: the real texture from the same view.</figcaption></figure>
  <ul class="col findings">
    <li><strong>Stable Diffusion inpainting does much better than on Suzanne.</strong> The sides, back and top continue the real front: white with black patches, softer-edged than the real ones and in other places. It is not that more was known: with 30° steps Suzanne's views were as well known and still got faces. More likely, most of what Spot still needs is body, not head, while every view of Suzanne is a head, where a face is the most common picture.</li>
    <li><strong>In a large unknown area it again draws what it has seen most:</strong> a face on the belly, in the middle of the bottom view, in both tries; and in the first try a lace-like patch and an orange dot on the rump.</li>
    <li><strong>A pixel score alone would miss most of this.</strong> By eye the masked autoencoder's gray cow is far worse, yet its color difference is no higher: a smooth average is never very far from anything, while a sharp patch in the wrong place is far off. The white and black shares show the difference.</li>
  </ul>
  <figure><img src="{img(SPOT / 'week4_renders_figure.png', width=1400)}" alt="Spot at five angles with five textures: the real front view alone (the rest gray), filled by the masked autoencoder (dark gray body), filled by Stable Diffusion inpainting in two tries (white with black patches; the first try has a lace-like patch on the rump at 180 degrees), and the real texture."><figcaption>Spot with each finished texture (90° shows the right side, 270° the left). The filled textures look darker than the real one because each view's lighting is baked into them and the render lights them again.</figcaption></figure>
</section>

<section>
  <h2>Possible next step</h2>
  <ul class="col findings">
    <li><strong>Keep the loop and let Gemini fill.</strong> Told which side it sees, Gemini kept one toy across its six views (weeks 4–6 and above) and put no face on the back. Step 17 is ready for it: for each view it names the two images to attach (the front view and the partly painted view) and prints the prompt; 9 images in all.</li>
  </ul>
</section>
'''

# --- Files ------------------------------------------------------------------------------------
new_rows = [
    ('scripts/16_views_around.py', 'Runs in Blender. Cameras around the model in small steps (10 views in 45° steps, or 14 in 30° steps); with <code>own=</code>, also the model with its real texture from each view (Spot\'s answer key).'),
    ('scripts/17_fill_view_by_view.py', 'Fills the texture view by view from Gemini\'s front image. Fillers: masked autoencoder, Stable Diffusion inpainting, or Gemini by hand (<code>--fillers gemini</code>).'),
    ('scripts/18_week4_summary.py', 'Numbers and figures for the view-by-view fill (weeks 6–8), with Spot\'s real texture as the answer key.'),
    ('scripts/mae_model.py', 'The masked autoencoder, written out in plain PyTorch (uses the authors\' published weights).'),
    ('suzanne/around/, suzanne/around30/, spot/around/', 'View-by-view results: one folder per filler, with every view before and after filling and the finished texture.'),
    ('scripts/7_multiview_views.py', 'Runs in Blender. Renders the 6 gray input views, their exact outlines and the two test image sets, and records how each view sees every point.'),
    ('scripts/8_compare_views.py', 'Plain Python. Which UV pieces each view sees, where the views disagree, and all views combined into one texture.'),
    ('scripts/9_outline_check.py', 'Plain Python. Compares the outline in each Gemini image with the model\'s real outline.'),
    ('scripts/texture_utils.py', 'Image helpers shared by steps 2 and 8.'),
    ('suzanne/multiview/inputs/', 'The 6 gray views to give Gemini, and their outlines.'),
    ('suzanne/multiview/gemini_side/', 'Gemini\'s images (view1.png … view6.png).'),
    ('suzanne/multiview/gemini_side_aligned/', 'The same images lined up with the model\'s outline (made by step 9).'),
    ('suzanne/multiview/gemini_side_mixed/', 'The front image as Gemini drew it, with views 2–6 lined up (made by step 9).'),
    ('suzanne/multiview/coverage/, results/, outline/', 'Maps and numbers from steps 8 and 9.'),
    ('scripts/10_shape_maps.py', 'Runs in Blender. Contour drawing (outline + suggestive contours), depth and normal maps for each view.'),
    ('scripts/11_new_model.py', 'Runs in Blender. Sets up another model (Spot) the way Suzanne was set up: size, 6 views, gray inputs, UV data.'),
    ('scripts/12_controlnet.py', 'Stable Diffusion 1.5 + ControlNet: one image per view, map type and seed.'),
    ('scripts/13_render_textures.py', 'Runs in Blender. Renders any model with each blended texture at 0°, 45°, 90°, 180° and 270°.'),
    ('scripts/14_week3_summary.py', 'Scores (outline match, agreement between views) and figures for the shape maps and ControlNet (weeks 6–8).'),
    ('scripts/15_paint_in_order.py', 'Paints the views one after another, each keeping what earlier views painted.'),
    ('scripts/run_week3.sh', 'Re-runs the shape-map and ControlNet experiments of weeks 6–8 (add <code>generate</code> to also remake the images, about 3 hours).'),
    ('spot/', 'Spot the cow (Keenan Crane, public domain): the same folders as suzanne/.'),
    ('gemini_week3/', 'Gemini inputs and prompts for weeks 6–8 (Suzanne with contour lines, depth map, normal map); Gemini\'s images are saved next to the inputs. <code>later_spot.md</code>: optional Spot prompts.'),
    ('suzanne/multiview/gemini_lines/, gemini_normal/, gemini_depth/', 'PNG copies of Gemini\'s images from weeks 6–8 from <code>gemini_week3/</code>, read by the scripts (the depth run has views 1–4).'),
    ('report/', 'This page: <code>build_report.py</code> rebuilds it from the current results.'),
]
rows = ''.join(f'<tr><td>{a}</td><td>{b}</td></tr>' for a, b in new_rows) + ''.join(old_rows)
files = f'''
<section id="files">
  <h2>Files and how to re-run</h2>
  <div class="files"><table><thead><tr><th>File</th><th>What it does</th></tr></thead><tbody>{rows}</tbody></table></div>
  <p class="col">From the <code>texture-project</code> folder, one command re-runs everything (about three minutes), then one more rebuilds this page:</p>
  <pre>zsh scripts/run_all.sh
python3 report/build_report.py</pre>
</section>'''

css = '''
.week-head { display: grid; gap: 12px; padding-top: 28px; border-top: 3px solid var(--accent); }
.week-title { font-size: clamp(1.7rem, 4vw, 2.3rem); }
nav.weeks { display: flex; flex-wrap: wrap; gap: 12px; }
nav.weeks a { display: grid; gap: 2px; padding: 10px 14px; background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; color: var(--ink); text-decoration: none; min-width: 0; }
nav.weeks a:hover, nav.weeks a:focus-visible { border-color: var(--accent); outline: none; }
nav.weeks span { font: 500 0.75rem/1.2 var(--mono); color: var(--accent); letter-spacing: 0.05em; text-transform: uppercase; }
ol.plan { list-style: none; margin: 0; padding: 0; display: grid; gap: 14px; max-width: 78ch; counter-reset: step; }
ol.plan li { display: grid; grid-template-columns: 5.5rem minmax(0, 1fr); gap: 14px; background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: 16px; }
ol.plan li > div { display: grid; gap: 8px; min-width: 0; }
ol.plan .time { font: 500 0.8rem/1.4 var(--mono); color: var(--accent); }
ol.plan pre { white-space: pre-wrap; }
@media (max-width: 520px) { ol.plan li { grid-template-columns: 1fr; gap: 6px; } }
.split { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); gap: 20px; align-items: start; }
@media (max-width: 760px) { .split { grid-template-columns: 1fr; } }
ul.findings { margin: 0; padding-left: 1.2rem; display: grid; gap: 8px; }
.status { background: var(--surface); border: 1px dashed var(--accent); border-radius: 8px; padding: 14px 16px; max-width: 78ch; }
.part-head { display: grid; gap: 12px; padding-top: 24px; border-top: 1px solid var(--rule); }
.part-title { font-size: clamp(1.4rem, 3vw, 1.8rem); }
details { display: grid; gap: 16px; }
details summary { cursor: pointer; color: var(--accent); font-weight: 600; }
details[open] summary { margin-bottom: 16px; }
'''

header = '''
<header class="col" style="display:grid; gap:14px">
  <span class="eyebrow">Honors project · progress updates</span>
  <h1>From Pixels to Surfaces</h1>
  <p class="lede">Do textures from 2D generative image models fit the 3D shape they are painted on? Weeks 2–6 follow one test model, Blender's Suzanne, textured by Gemini; weeks 6–8 add a second model, a generator that is given the shape, and a texture filled in view by view from one front image.</p>
  <nav class="weeks" aria-label="Updates">
    <a href="#week3"><span>Weeks 6–8 · Nov 14–16</span>Giving the generator the shape; filling view by view</a>
    <a href="#week2"><span>Weeks 4–6 · Oct 31</span>Six views of Suzanne</a>
    <a href="#week1"><span>Weeks 2–4 · Oct 19–20</span>Filling the side the camera never saw</a>
    <a href="#files"><span>Reference</span>Files and how to re-run</a>
  </nav>
</header>
'''
main = main.replace('<section class="col week-head">\n  <span class="eyebrow">Weeks 2–4', '<section class="col week-head" id="week1">\n  <span class="eyebrow">Weeks 2–4', 1)
page = head + css + '</style>\n\n<main class="page">\n' + header + week3 + week4 + week2 + main + files + '\n</main>\n'
(HERE / 'report.html').write_text(page)
print('wrote', HERE / 'report.html', len(page) // 1024, 'KB')
