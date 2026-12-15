#!/bin/zsh
# Week 3: shape maps, a second model (Spot), ControlNet, and painting views in order.
# From the texture-project folder:  zsh scripts/run_week3.sh          (scoring and figures, ~10 min)
#                                   zsh scripts/run_week3.sh generate (also regenerates all images, ~3 h with cooling pauses)
set -e
cd "$(dirname "$0")/.."
B=/Applications/Blender.app/Contents/MacOS/Blender
PY=.venv/bin/python     # Stable Diffusion, ControlNet and rembg live in this environment

echo "11 set up Spot";            $B -b suzanne/synthesis/suzanne_synthesis.blend --python scripts/11_new_model.py -- \
                                      spot/download/spot/spot_quadrangulated.obj spot 180 spot/download/spot/spot_texture.png | grep STEP11
echo "10 shape maps";             $B -b suzanne/synthesis/suzanne_synthesis.blend --python scripts/10_shape_maps.py | grep STEP10
                                  $B -b spot/synthesis/spot.blend --python scripts/10_shape_maps.py -- spot/multiview Spot | grep STEP10
if [[ "$1" == "generate" ]]; then
  # --rest 40: a 40-second pause after every image keeps the laptop from running hot for hours
  echo "12 ControlNet";          $PY scripts/12_controlnet.py suzanne --controls depth lines --seeds 0 1 2 --rest 40 | grep -E "seed|STEP12"
                                 $PY scripts/12_controlnet.py suzanne --controls normal gray --seeds 0 1 --rest 40 | grep -E "seed|STEP12"
                                 $PY scripts/12_controlnet.py suzanne --controls canny depth+lines --seeds 0 --rest 40 | grep -E "seed|STEP12"
                                 $PY scripts/12_controlnet.py spot --controls depth lines gray normal canny --seeds 0 --rest 40 | grep -E "seed|STEP12"
  for m in suzanne spot; do
    echo "15 paint in order: $m"; $PY scripts/15_paint_in_order.py $m --seeds 0 --rest 40 | grep -E "seed|STEP15"
  done
fi
for m in suzanne spot; do
  echo "9 outlines: $m";          python3 scripts/9_outline_check.py $m | grep STEP9
  echo "8 compare views: $m";     python3 scripts/8_compare_views.py $m | grep STEP8
done
echo "13 renders";                $B -b suzanne/synthesis/suzanne_synthesis.blend --python scripts/13_render_textures.py -- suzanne Suzanne | grep STEP13
                                  $B -b spot/synthesis/spot.blend --python scripts/13_render_textures.py -- spot Spot spot/download/spot/spot_texture.png | grep STEP13
echo "14 numbers and figures";    $PY scripts/14_week3_summary.py | grep -E "STEP14|saved"
echo "Done. Rebuild the report with: python3 report/build_report.py"
