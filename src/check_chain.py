"""Replay rep 0 and score stable contact events from evaluate.py output."""
import argparse
import csv
from itertools import groupby
from pathlib import Path
import numpy as np
from env import PushTEnv
from geometry import V


def physical(scene, a):
    z = PushTEnv(legacy=True)
    z.seed(scene)
    o = z.reset()
    E = np.roll(V, -1, axis=0) - V

    def hit(arb, space, data):
        z._handle_collision(arb, space, data)
        bodies = [s.body for s in arb.shapes]
        if z.agent not in bodies or z.block not in bodies:
            return
        for p in arb.contact_point_set.points:
            q = np.array(z.block.world_to_local(p.point_a if bodies[0] == z.block else p.point_b))
            X = q - V
            dist = np.linalg.norm(X - E * np.clip((E * X).sum(1) / (E * E).sum(1), 0, 1)[:, None], axis=1)
            hits.update(np.flatnonzero(dist <= 0.5).tolist())
    z.collision_handeler.post_solve = hit
    edges = []
    for row in a:
        hits = set()
        assert np.max(abs(o - row[:5])) < 1e-05
        (o, _, _, info) = z.step(row[5:7])
        assert abs(info['coverage'] - row[10]) < 1e-06
        edges.append(next(iter(hits)) if len(hits) == 1 else -2 if hits else -1)
    return np.array(edges)


def assess(a, scene):
    hits = physical(scene, a)
    decisions = []
    i = 0
    for edge, segment in groupby(hits):
        length = len(list(segment))
        if edge >= 0 and length >= 3:
            start = i
            while start > max(0, i - 8) and hits[start - 1] == -1:
                start -= 1
            if start < i:
                decisions.append((a[start:i, 7] == edge).mean() > 0.5)
        i += length
    success = a[-1, 10] > .95
    valid = (np.isfinite(a).all() and (a[:-1, 11] == 0).all()
             and (a[-1, 11] == int(success)) and (success or len(a) == 300)
             and np.isin(a[:, 7], np.arange(8)).all()
             and ((0 <= a[:, 5:7]) & (a[:, 5:7] <= 512)).all()
             and ((0 <= a[:, 10]) & (a[:, 10] <= 1 + 1e-10)).all())
    legal = valid and bool(decisions) and all(decisions)
    return dict(scene=scene, events=len(decisions), correct=sum(decisions),
                legal=int(legal), success=int(success), joint=int(legal and success))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--confirmation', action='store_true')
    args = parser.parse_args()
    run = args.run
    if args.confirmation:
        from infer_confirmation import manifest
        scenes, _ = manifest(run.name)
    else:
        scenes = range(710000, 710200)
    tracks = np.load(run / 'final_rows.npz')['tracks']
    with (run / 'test.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['rep'] == '0']
    assert len(rows) == len(tracks) == 200
    results = []
    for i, (r, a) in enumerate(zip(rows, tracks)):
        assert int(r['scene']) == scenes[i]
        a = a[:int(r['steps'])]
        assert abs(a[:, 10].max() - float(r['max_coverage'])) < 1e-7
        results.append(assess(a, int(r['scene'])))
    with (run / 'chain.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print('Joint success (rep 0):', sum(r['joint'] for r in results) / len(results))
