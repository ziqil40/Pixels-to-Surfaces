"""Step 6 (plain Python): at each render angle, how much of the visible model is
Gemini's real texture vs filled in? Reads the coverage renders (green = Gemini kept,
red = synthesized) and counts pixels. Output: synthesis/invented_share.json

Run:  python3 scripts/6_invented_share.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / 'suzanne' / 'synthesis'
result = {}
for angle in [0, 45, 90, 180]:
    px = np.asarray(Image.open(OUT / 'renders' / f'coverage_{angle:03d}.png').convert('RGB'), np.float32)
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    model = np.abs(r - g) > 6                 # the gray background has r = g = b
    from_gemini = (g > r) & model            # trust blends green -> red; count the greener half
    result[angle] = round(float(from_gemini.sum() / model.sum()), 3)
(OUT / 'invented_share.json').write_text(json.dumps({'share_of_visible_model_from_gemini': result}, indent=2))
print(result)
