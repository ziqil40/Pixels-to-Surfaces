"""Builds report.html: a project header, then one section per week (newest first).

Week 1 is the page published on Oct 20 (week1_recovered.html, images included). Week 2 is
assembled from the current figures and numbers, so re-running it picks up new results.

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
                      '<section class="col week-head">\n  <span class="eyebrow">Week 1 · Oct 19–20</span>\n'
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
combined = (f'<figure><img src="{img(SYN / "combined_figure.png", width=1600)}" alt="Suzanne at four angles: untextured, with the 6 Gemini views combined into one texture, and last week&#39;s result. The combined texture has brown fur all around and a face only on the front, with a pale patch behind the ear at 90 degrees."><figcaption>The 6 views blended into one texture, each weighted by how clearly it saw each spot. The head is brown fur all around, with the face only on the front. The pale patch behind the ear at 90° is a spot hidden behind the ear in all 6 views; spots no view sees ({pct(gem["share_unseen"])} of the surface) are filled with plain gray.</figcaption></figure>'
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
  <span class="eyebrow">Week 2 · Oct 31</span>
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
  <p class="col">The 6 camera positions come from last week's coverage study: starting from the front, each one adds the most surface the others haven't seen clearly. All are at the original camera's distance, and the light moves with the camera, so every view is lit the same way. View 1 is pixel-for-pixel identical to last week's gray render.</p>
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
  <p class="col">The 6 views of this week, against {pct(fur["iou"])} for last week's front view:</p>
  <div class="files"><table><thead><tr><th>View</th><th>Position</th><th>IoU</th></tr></thead><tbody>{iou_rows}</tbody></table></div>
  <p class="col muted">This week's front view, made from the same gray image with almost the same prompt as last week, came out much larger ({pct(ious[1])} vs {pct(fur["iou"])}). Gemini's results vary from run to run, so a fair test needs several runs per view.</p>
</section>

<section>
  <h2>Adjustments: lining up and majority vote</h2>
  <p class="col">Two changes to how the 6 views are combined into one texture, tested one at a time and together.</p>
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

  <h3>Majority vote instead of blending</h3>
  <p class="col">Blending averages every view, so where one view paints brown and another cream, the spot turns tan. With a majority vote, each view backs the colors close to its own, with its weight; the color with the most support wins, and only the views that agree with it are averaged. If 70% of the weight at a spot is brown, the spot is brown. Two colors count as the same if they differ by less than 25 (ΔE with lightness counted half, so light and shadow on the same fur don't split it; a stricter 15 broke the back of the head into patches).</p>
  <ul class="col findings">
    <li><strong>The vote overrules at least one view on {pct(gem["share_outvoted"])} of the surface.</strong> There, edges between brown and cream come out sharper instead of mixing, for example at the back of the head (180°).</li>
    <li><strong>The overall look barely changes</strong>, because a vote needs several views: {pct(cov["by_number_of_views"]["1"])} of the surface is seen clearly by only one view, so there is nothing to vote against.</li>
  </ul>
  <figure><img src="{img(SYN / 'fixes_figure.png', width=1600)}" alt="Four rows of Suzanne at four angles: the blend, majority vote, lined up plus blend, lined up plus majority vote."><figcaption>Rows: the blend from above; majority vote; lined up + blend; lined up + majority vote. The pale patch behind the ear at 90°, in every row, is a spot no view sees.</figcaption></figure>
</section>

<section>
  <h2>Possible next steps</h2>
  <ul class="col findings">
    <li><strong>Line up using what is inside the outline</strong> (eyes, nose, the edge of the cream face), or let each part of an image move by a different amount (a flexible warp): Gemini changes the shape, not only the size, so one scale and shift per view can't fit everything.</li>
    <li><strong>Fill the {pct(gem["share_unseen"])} that no view sees</strong> from the surrounding surface, as last week's fill did for the single view.</li>
    <li><strong>Repeat with the zebra texture.</strong> Brown fur hides small mismatches; stripes have to continue from one view into the next, which is a much stricter test of consistency.</li>
    <li><strong>Compare with a model that is forced to follow the shape</strong>, such as the depth-guided SDXL from the first baseline.</li>
  </ul>
</section>
'''

# --- Files ------------------------------------------------------------------------------------
new_rows = [
    ('scripts/7_multiview_views.py', 'Runs in Blender. Renders the 6 gray input views, their exact outlines and the two test image sets, and records how each view sees every point.'),
    ('scripts/8_compare_views.py', 'Plain Python. Which UV pieces each view sees, where the views disagree, and all views combined into one texture.'),
    ('scripts/9_outline_check.py', 'Plain Python. Compares the outline in each Gemini image with the model\'s real outline.'),
    ('scripts/texture_utils.py', 'Image helpers shared by steps 2 and 8.'),
    ('suzanne/multiview/inputs/', 'The 6 gray views to give Gemini, and their outlines.'),
    ('suzanne/multiview/gemini_side/', 'Gemini\'s images (view1.png … view6.png).'),
    ('suzanne/multiview/gemini_side_aligned/', 'The same images lined up with the model\'s outline (made by step 9).'),
    ('suzanne/multiview/gemini_side_mixed/', 'The front image as Gemini drew it, with views 2–6 lined up (made by step 9).'),
    ('suzanne/multiview/coverage/, results/, outline/', 'Maps and numbers from steps 8 and 9.'),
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
'''

header = '''
<header class="col" style="display:grid; gap:14px">
  <span class="eyebrow">Honors project · progress updates</span>
  <h1>Suzanne's Unseen Side</h1>
  <p class="lede">Do textures from 2D generative image models fit the 3D shape they are painted on? Each update follows one test model, Blender's Suzanne, textured by Gemini.</p>
  <nav class="weeks" aria-label="Updates">
    <a href="#week2"><span>Week 2 · Oct 31</span>Six views of Suzanne</a>
    <a href="#week1"><span>Week 1 · Oct 19–20</span>Filling the side the camera never saw</a>
    <a href="#files"><span>Reference</span>Files and how to re-run</a>
  </nav>
</header>
'''
main = main.replace('<section class="col week-head">\n  <span class="eyebrow">Week 1', '<section class="col week-head" id="week1">\n  <span class="eyebrow">Week 1', 1)
page = head + css + '</style>\n\n<main class="page">\n' + header + week2 + main + files + '\n</main>\n'
(HERE / 'report.html').write_text(page)
print('wrote', HERE / 'report.html', len(page) // 1024, 'KB')
