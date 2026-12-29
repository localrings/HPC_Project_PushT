import numpy as np
from PIL import Image, ImageDraw
from functools import lru_cache
from geometry import world, GOAL


@lru_cache(None)
def base(size):
    im = Image.new("RGB", (512, 512), "white")
    d = ImageDraw.Draw(im)
    d.line(
        [(5, 506), (5, 5), (506, 5), (506, 506), (5, 506)], fill="LightGray", width=4
    )
    d.polygon(list(map(tuple, world(GOAL))), fill="LightGreen")
    return im


def render(o, size=128):
    x, y, u, v, c, s = map(float, o)
    im = base(size).copy()
    d = ImageDraw.Draw(im)
    d.polygon(
        list(map(tuple, world(np.array([u, v, np.arctan2(s, c)])))),
        fill="LightSlateGray",
    )
    d.ellipse((x - 15, y - 15, x + 15, y + 15), fill="RoyalBlue")
    return np.asarray(im.resize((size, size), Image.Resampling.BILINEAR))


def proprio(o, ts):
    v = np.diff(o[:, :2], axis=0, prepend=o[:1, :2]) * 10
    v[ts == 0] = 0
    return np.c_[o[:, :2], v, ts > 0].astype("f")
