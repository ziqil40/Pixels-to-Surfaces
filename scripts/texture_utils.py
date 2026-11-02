"""Small image helpers shared by steps 2 and 8."""
import numpy as np


def pad_islands(img, covered, iters=8):
    # Edge padding: grow each UV piece's colors a few pixels outward, so Blender's texture
    # filtering at a piece's border doesn't pick up colors from the gap next to it.
    img = img.copy(); filled = covered.copy()
    for _ in range(iters):
        acc = np.zeros_like(img); cnt = np.zeros(filled.shape, np.float32)
        for shift in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            acc += np.roll(img * filled[..., None], shift, (0, 1))
            cnt += np.roll(filled, shift, (0, 1))
        grow = ~filled & (cnt > 0)
        img[grow] = acc[grow] / cnt[grow][:, None]
        filled |= grow
    return img


def bilinear(img, x, y):
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001); y = np.clip(y, 0, h - 1.001)
    x0 = x.astype(int); y0 = y.astype(int); fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
