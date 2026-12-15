# From Pixels to Surfaces: Evaluating the 3D Consistency of AI-Generated Textures

Do 2D generative image models produce textures that are consistent with 3D geometry? A UC Irvine
ICS Honors research project: a Blender + Python pipeline projects AI-generated textures (Gemini,
and Stable Diffusion 1.5 for comparison) onto 3D meshes, renders them from multiple viewpoints,
and measures where the textures break down. The test models are Blender's Suzanne and Keenan
Crane's Spot the cow, whose own texture serves as an answer key.

- **Weeks 2–4:** texture Suzanne from one Gemini image of the front, then fill the parts the camera
  never saw with texture synthesis (image quilting).
- **Weeks 4–6:** give Gemini 6 views of Suzanne and measure whether the textures agree where the
  views overlap. Also tests lining each image up with the model's outline.
- **Weeks 6–8:** give the generator the shape (contour lines, depth and normal maps, with Gemini and
  with ControlNet), and fill a texture view by view from one front image (masked autoencoder,
  Stable Diffusion inpainting), on Suzanne and Spot.

The weekly report is `report/report.html` (one self-contained page with all figures).

## Layout

| Folder | Contents |
|---|---|
| `scripts/` | The pipeline, steps 1–18; each file explains what it does at the top |
| `report/` | `build_report.py` builds `report.html` from the current results |
| `explainers/` | Figures that explain image quilting |
| `suzanne/` | Blender scenes, Gemini images, and all Suzanne results |
| `suzanne/multiview/gemini_side/` | The 6 Gemini images used in weeks 4–6 |
| `suzanne/around/`, `suzanne/around30/` | View-by-view filling, in 45° and 30° steps |
| `spot/` | The same for Spot; `spot/download/spot/` holds the mesh and its real texture |
| `gemini_week3/` | Gemini inputs and prompts for weeks 6–8 |

## Running

Steps that run in Blender need Blender 5.1 or later. Steps 2, 4, 6, 8 and 9 and the report need
Python 3 with numpy and Pillow. Steps 12, 14, 15, 17 and 18 also need PyTorch, diffusers,
scikit-image, scipy and rembg.

```sh
zsh scripts/run_all.sh          # weeks 2–6, about a minute
zsh scripts/run_week3.sh        # steps 10–15: scoring and figures (add "generate" to remake the images)
python3 report/build_report.py  # rebuild the report
```

Steps 16–18 (view-by-view filling) are run one at a time, with the commands at the top of each
script. The two run scripts expect a Mac (zsh, Blender in `/Applications`). On other systems, run
every step that way.
