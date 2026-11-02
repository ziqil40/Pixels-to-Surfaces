#!/bin/zsh
# Re-runs the whole pipeline. From the texture-project folder:  zsh scripts/run_all.sh
set -e
cd "$(dirname "$0")/.."
B=/Applications/Blender.app/Contents/MacOS/Blender

echo "0/6 test the course quilting code";  python3 scripts/test_course_quilting.py | grep -v "library has"
echo "1/6 unwrap + what the camera saw";   $B -b suzanne/suzanne_project.blend --python scripts/1_unwrap_and_visibility.py | grep STEP1
echo "2/6 fill with synthesized fur";      python3 scripts/2_fill_with_synthesis.py | grep -v STEP2
echo "    6-view experiment: views";        $B -b suzanne/synthesis/suzanne_synthesis.blend --python scripts/7_multiview_views.py | grep STEP7
echo "    6-view experiment: outlines + lining up"; python3 scripts/9_outline_check.py | grep -v STEP9
echo "    6-view experiment: compare";      python3 scripts/8_compare_views.py | grep -v STEP8
echo "3/6 render comparison";              $B -b suzanne/synthesis/suzanne_synthesis.blend --python scripts/3_render_comparison.py | grep -E "rendered|STEP3"
echo "4/6 comparison figure";              python3 scripts/4_make_figure.py
echo "5/6 multi-view coverage";            $B -b suzanne/synthesis/suzanne_synthesis.blend --python scripts/5_view_coverage.py | grep STEP5
echo "6/6 share of each view from Gemini"; python3 scripts/6_invented_share.py
echo "Done. Results are in suzanne/synthesis/"
