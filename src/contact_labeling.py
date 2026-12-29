"""Invalid=-1. All temporal processing is confined to a demonstration."""

import numpy as np

def runs(x, ep):
    b = np.flatnonzero(np.r_[True, (np.diff(x) != 0) | (np.diff(ep) != 0), True])
    return zip(b[:-1], b[1:])


def targets(c, ep, d, confidence, stable, bridge, bridge_gap, lookahead, barrier):
    # Require consecutive observations before bridging already-confirmed segments.
    y = np.full(len(c), -1, dtype="i8")
    solid = np.zeros(len(c), bool)
    merged = solid.copy()
    lead = np.full(len(c), -1, dtype="i8")
    score = np.zeros(len(c), "f4")
    last = None
    for i, j in runs(c, ep):
        if c[i] <= 0 or j - i < stable:
            continue
        solid[i:j] = True
        y[i:j] = c[i]
        score[i:j] = confidence[i:j]
        lead[i:j] = 0
        if (
            last is not None
            and ep[i] == ep[last - 1]
            and c[i] == c[last - 1]
            and 0 < i - last <= bridge
        ):
            if np.all((c[last:i] <= 0) & (abs(d[last:i]) <= bridge_gap)):
                y[last:i] = c[i]
                merged[last:i] = True
                score[last:i] = 0.5 * min(confidence[last - 1], confidence[i])
                lead[last:i] = np.arange(i - last, 0, -1)
        last = j
    # Never look through a long ambiguous contact or a competing short touch.
    for start, end in runs(ep, ep):
        nxt = None
        unclear = 0
        blocked = False
        for t in range(end - 1, start - 1, -1):
            if solid[t]:
                nxt = t
                blocked = False
                unclear = 0
            elif merged[t]:
                unclear = 0
            elif c[t] != 0:
                unclear += 1
                if unclear >= barrier or (
                    c[t] > 0 and nxt is not None and c[t] != c[nxt]
                ):
                    nxt = None
                    blocked = True
            else:
                unclear = 0
                if nxt is not None and nxt - t <= lookahead:
                    y[t] = c[nxt]
                    lead[t] = nxt - t
                    score[t] = confidence[nxt] / (1 + (nxt - t) / lookahead)
                elif nxt is None and not blocked:
                    y[t] = 0
                    score[t] = confidence[t]
    switch = np.zeros(len(c), bool)
    for start, end in runs(ep, ep):
        idx = np.flatnonzero(y[start:end] >= 0) + start
        switch[idx[1:]] = np.diff(y[idx]) != 0
    return dict(
        target_edge=y,
        target_valid=y >= 0,
        target_confidence=score,
        stable_contact=solid,
        merged=merged,
        lookahead_steps=lead,
        contact_switch=switch,
    )


def label(b, gap, penetration, margin, wall, **time):
    dist = b["contact_distance"]
    near = np.sort(dist)[:, :2]
    d = near[:, 0]
    sep = near[:, 1] - d
    raw = dist.argmin(1) + 1
    n = b["n_contacts"] > 0
    ep = b["episode_id"]
    possible_wall = b["block_wall_gap"] <= wall
    multi = (near[:, 1] <= gap) | (sep <= margin)
    geo = (d <= gap) & ~b["inside"]
    ambiguous = geo & multi
    deep = (d < -penetration) | b["inside"]
    free = (d > gap) & ~deep & (~n | possible_wall)
    hit = n & geo & ~multi & ~deep & ~possible_wall
    c = np.where(hit, raw, np.where(free, 0, -1))
    # Heuristic quality scores, not calibrated probabilities.
    conf = np.where(
        hit,
        np.clip(sep / (sep + margin), 0, 1) / (1 + abs(d)),
        np.where(free, np.where(n, 0.5, 1.0), 0),
    ).astype("f4")
    # Online proxy is intentionally independent of future denoising.
    online = np.where(
        geo & ~multi & ~deep & ~possible_wall, raw, np.where((d > gap) & ~deep, 0, -1)
    )
    isolated = np.zeros(len(c), bool)
    isolated[1:-1] = (
        (ep[:-2] == ep[2:]) & (c[1:-1] > 0) & (c[:-2] != c[1:-1]) & (c[2:] != c[1:-1])
    )
    c[isolated] = -1
    conf[isolated] = 0
    return dict(
        nearest_edge=raw,
        geometry_hit=geo,
        ambiguous=ambiguous,
        deep=deep,
        possible_wall=possible_wall,
        isolated=isolated,
        contact_edge=c,
        contact_valid=c >= 0,
        contact_confidence=conf,
        causal_mode=online,
        **targets(c, ep, d, conf, **time),
    )
