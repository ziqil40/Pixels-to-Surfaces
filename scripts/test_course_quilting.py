"""Checks that the ported course code still behaves like the original assignment.

Run:  python3 scripts/test_course_quilting.py
"""
import numpy as np

from course_quilting import quilt_demo, shortest_path, stitch

# --- The shortest_path tests from the assignment ------------------------------
tests = {
    'diagonal / boundary': ([[0, 10, 10, 10], [10, 0, 10, 10], [10, 10, 0, 10], [10, 10, 10, 0]], [0, 1, 2, 3]),
    'zig-zag': ([[10, 0, 10], [10, 10, 0], [10, 0, 10], [10, 10, 0]], [1, 2, 1, 2]),
    'given example': ([[1, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 0], [0, 1, 1, 0]], [1, 2, 3, 3]),
    # The assignment's "greedy failure" case ([[0,5,5],[0,5,5],[100,0,0]]) is solved by greedy
    # search too (path [0,0,1], cost 0). This one really traps greedy: greedy goes
    # 0 -> 0 -> 0 for a total of 10, the shortest path is 1 -> 2 -> 2 for a total of 1.
    'greedy failure': ([[0, 1, 2], [5, 5, 0], [5, 5, 0]], [1, 2, 2]),
}
for name, (costs, expected) in tests.items():
    path = shortest_path(np.array(costs, float))
    assert np.array_equal(path, expected), f'{name}: got {path}, expected {expected}'
    print(f'ok  shortest_path: {name}')

# --- The stitch() shape check from the assignment, in grayscale and color -------
for shape in [(20, 20), (20, 20, 3)]:
    S = stitch(np.random.rand(*shape), np.random.rand(*shape) + 2, 10)
    assert S.shape[:2] == (20, 30)
print('ok  stitch: grayscale and color')

# --- The color port must give exactly the grayscale result on a gray image ------
rng = np.random.default_rng(1)
gray = rng.random((60, 60))
np.random.seed(0)
out_gray = quilt_demo(gray, ntilesout=(4, 4), tilesize=(15, 15), overlap=4, k=3)
np.random.seed(0)
out_color = quilt_demo(np.stack([gray] * 3, axis=2), ntilesout=(4, 4), tilesize=(15, 15), overlap=4, k=3)
assert np.allclose(out_color, out_gray[:, :, None])
print('ok  quilt_demo: color version reproduces the grayscale version exactly')
print('All tests passed.')
