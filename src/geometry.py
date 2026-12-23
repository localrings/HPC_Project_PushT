"""PushTEnv.add_tee: length 4, scale 30. Body origin != center of gravity."""

import numpy as np

V = np.array(
    [
        [-60, 0],
        [60, 0],
        [60, 30],
        [15, 30],
        [15, 120],
        [-15, 120],
        [-15, 30],
        [-60, 30],
    ],
    float,
)
RADIUS = 15.0
GOAL = np.array([256.0, 256.0, np.pi / 4])


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def world(pose):
    return V @ rot(pose[..., 2]).swapaxes(-2, -1) + pose[..., None, :2]


def local(s):
    return np.einsum("ni,nij->nj", s[:, :2] - s[:, 2:4], rot(s[:, 4]))


def geometry(s):
    p = local(s)
    e = np.roll(V, -1, axis=0) - V
    x = p[:, None] - V
    u = np.clip((x * e).sum(-1) / (e * e).sum(-1), 0, 1)
    d = np.linalg.norm(x - u[..., None] * e, axis=2) - RADIUS
    v = world(s[:, 2:])
    wall = np.minimum(v - 7, 504 - v).min((1, 2))
    aw = np.minimum(s[:, :2] - 7, 504 - s[:, :2]).min(1) - RADIUS
    inside = ((abs(p[:, 0]) < 60) & (p[:, 1] > 0) & (p[:, 1] < 30)) | (
        (abs(p[:, 0]) < 15) & (p[:, 1] >= 30) & (p[:, 1] < 120)
    )
    return dict(
        contact_distance=d.astype("f4"),
        agent_local=p.astype("f4"),
        block_wall_gap=wall.astype("f4"),
        agent_wall_gap=aw.astype("f4"),
        inside=inside,
    )
