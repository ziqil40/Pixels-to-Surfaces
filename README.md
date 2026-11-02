# Monkey See, Monkey Paint

Texture consistency on 3D models: a UC Irvine ICS Honors research project. Do textures made by 2D image generators (Gemini) stay
consistent with a 3D model's geometry? The test model is Blender's Suzanne.

- **Week 1:** texture Suzanne from one Gemini image of the front, then fill the parts the camera
  never saw with texture synthesis (image quilting).
- **Week 2:** give Gemini 6 views of Suzanne and measure whether the textures agree where the
  views overlap. Also tests lining each image up with the model's outline, and a majority vote
  in place of blending.

The weekly report is `report/report.html` (one self-contained page with all figures).

## Layout

| Folder | Contents |
|---|---|
| `scripts/` | The pipeline, steps 1–9; each file explains what it does at the top |
| `report/` | `build_report.py` builds `report.html` from the current results |
| `explainers/` | Figures that explain image quilting |
| `suzanne/` | Blender scenes, Gemini images, and all results |
| `suzanne/multiview/gemini_side/` | The 6 Gemini images used in week 2 |

## Running

Needs Blender 5.1 at `/Applications/Blender.app` and Python 3 with numpy and Pillow.

```sh
zsh scripts/run_all.sh          # the whole pipeline, about a minute
python3 report/build_report.py  # rebuild the report
```
