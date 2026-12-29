"""Reconstruct every metric from pool files. Run from the repository root."""
import csv
import json
import hashlib
import zipfile
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path('runs/decoding_ablation')
MODES = ('sampling', 'argmax', 'shuffle', 'uniform', 'average')
DETERMINISTIC = ('argmax', 'average')
SEEDS = (42, 43, 44)
RUNS = ('S-R_D1_42_v7', 'S-R_D1_43', 'S-R_D1_44')
METRICS = ('success', 'max_coverage', 'severe', 'jerk', 'switch_rate', 'changed_rate',
           'gt90', 'finish_given90', 'fallback_episode_rate', 'fallback_step_rate', 'prefix_switch_rate', 'delta_pp')


def save(name, rows):
    with (ROOT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    valid = [x for x in values if x is not None]
    return st.mean(valid) if valid else None


def pool(seed, mode, rep, ref, scenes):
    folder = ROOT / str(seed)
    path = folder / mode / f'{rep}.npz'
    with np.load(path) as data:
        meta = json.loads(str(data['meta']))
        rows = json.loads(str(data['rows']))
        actions, coverage, proposed, used, perm = (data[k] for k in
            ('actions', 'coverage', 'proposed', 'used', 'perm'))
        command = json.loads(str(data['command']))
    assert (meta['seed'], meta['mode'], meta['sha256'], meta['scenes']) == (seed, mode, ref['sha256'], scenes)
    assert [(r['scene'], r['rep']) for r in rows] == [(s, rep) for s in scenes]
    lengths = np.array([r['steps'] for r in rows])
    mask = np.arange(300) < lengths[:, None]
    assert lengths.min() >= 1 and lengths.max() <= 300
    assert np.array_equal(proposed >= 0, mask) and proposed.max() < 8
    assert np.array_equal(used >= 0, mask & (mode != 'average')) and used.max() < 8
    assert np.array_equal(perm >= 0, mask & (mode == 'shuffle'))
    if mode == 'sampling':
        assert np.array_equal(used, proposed)
    if mode == 'uniform':
        for j, s in enumerate(scenes):
            expected = np.random.default_rng([61002, seed, s, rep]).integers(8, size=300)
            assert np.array_equal(used[j, :lengths[j]], expected[:lengths[j]])
    if mode == 'shuffle':
        source = folder / 'sampling' / path.name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == meta['donor_sha256']
        with np.load(source) as data:
            bank = data['used']
        p = perm[:, 0]
        assert np.array_equal(np.sort(p), np.arange(200)) and np.all(p != np.arange(200))
        assert np.all((perm == p[:, None]) | ~mask)
        duration = (bank[p] >= 0).sum(1)
        expected = bank[p[:, None], np.minimum(np.arange(300), duration[:, None]-1)]
        assert np.array_equal(used[mask], expected[mask])
    episodes = []
    for j, r in enumerate(rows):
        n = r['steps']
        c = coverage[j, :n]
        u = used[j, :n]
        peak = float(c.max())
        assert peak == r['max_coverage'] and int(peak > .95) == r['success']
        assert not (c[:-1] > .95).any() and (n == 300 or peak > .95)
        replay = mode == 'shuffle'
        discrete = mode != 'average'
        prefix = u[:duration[j]] if replay else []
        near = np.flatnonzero(c > .9)
        episodes.append(dict(seed=seed, mode=mode, scene=r['scene'], rep=rep, success=r['success'],
            max_coverage=peak, severe=int(peak < .8), steps=n,
            jerk=float(np.linalg.norm(np.diff(actions[j, :n], n=3, axis=0), axis=1).mean()) if n>3 else None,
            switch_rate=float(np.mean(np.diff(u)!=0)) if discrete and n>=2 else None,
            changed_rate=float(np.mean(u != proposed[j, :n])) if discrete else None,
            prefix_switch_rate=float(np.mean(np.diff(prefix)!=0)) if len(prefix)>1 else None,
            success_before_hold=int(peak>.95 and n<=duration[j]) if replay else None,
            donor_scene=scenes[p[j]] if replay else None, donor_steps=int(duration[j]) if replay else None,
            fallback_steps=max(0, n-int(duration[j])) if replay else 0,
            gt90=int(bool(len(near))), first_gt90=int(near[0]+1) if len(near) else None))
    counts = []
    for kind, edges in [('proposed', proposed), ('used', used)]:
        if kind == 'used' and mode == 'average':
            continue
        for edge, count in enumerate(np.bincount(edges[mask], minlength=8)):
            counts.append(dict(seed=seed, mode=mode, rep=rep, kind=kind, edge=edge,
                               count=int(count), frequency=float(count/mask.sum())))
    return episodes, counts, dict(meta, rep=rep, command=command)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['scene']].append(row)
    assert len(groups) == 200 and len(set(map(len, groups.values()))) == 1
    stats = {k:mean(mean(r[k] for r in g) for g in groups.values()) for k in METRICS[:7]}
    wins = sum(r['success'] for r in rows)
    near = sum(r['gt90'] for r in rows)
    steps = sum(r['steps'] for r in rows)
    held = sum(r['fallback_steps'] for r in rows)
    affected = sum(r['fallback_steps']>0 for r in rows)
    replay = rows[0]['mode']=='shuffle'
    return dict(n=len(rows), wins=wins, **stats, n_gt90=near, finish_given90=wins/near if near else None,
                prefix_switch_rate=mean(r['prefix_switch_rate'] for r in rows),
                wins_before_hold=sum(r['success_before_hold'] for r in rows) if replay else None,
                steps=steps, fallback_episodes=affected, fallback_steps=held,
                fallback_episode_rate=affected/len(rows) if replay else None,
                fallback_step_rate=held/steps if replay else None)


def main():
    with zipfile.ZipFile('results/confirmation/records.zip') as z:
        scenes = json.loads(z.read('scenes.json'))['seeds']
    with open('results/confirmation/runs.csv') as f:
        archive = {r['run']:r for r in csv.DictReader(f)}
    episodes, counts, seeds, reps, metadata = [], [], [], [], []
    for seed, run in zip(SEEDS, RUNS):
        ref = archive[run]
        baseline = {}
        for mode in MODES:
            rows = []
            for rep in range(1 if mode in DETERMINISTIC else 8):
                batch, freq, meta = pool(seed, mode, rep, ref, scenes)
                metadata.append(meta)
                counts.extend(freq)
                rows.extend(batch)
                stats = summarize(batch)
                if mode=='sampling':
                    baseline[rep] = stats['success']
                reps.append(dict(seed=seed, mode=mode, rep=rep, **stats,
                    paired_delta_pp=100*(stats['success']-baseline[rep]) if mode not in DETERMINISTIC else None))
            episodes.extend(rows)
            stats = summarize(rows)
            if mode=='sampling':
                control = stats['success']
            seeds.append(dict(seed=seed, mode=mode, **stats, delta_pp=100*(stats['success']-control),
                archived_sampling=float(ref['success']) if mode=='sampling' else None,
                archive_delta_pp=100*(control-float(ref['success'])) if mode=='sampling' else None))
    summary = []
    for mode in MODES:
        group = [r for r in seeds if r['mode']==mode]
        row = dict(mode=mode, seeds=len(group), n=sum(r['n'] for r in group),
                   wins=sum(r['wins'] for r in group), n_gt90=sum(r['n_gt90'] for r in group))
        for k in METRICS:
            vals = [r[k] for r in group if r[k] is not None]
            row[k] = mean(vals)
            row[k+'_sd'] = st.stdev(vals) if len(vals)>1 else None
        summary.append(row)
    assert len(episodes)==15600
    for name, records in [('episodes', episodes), ('edge_counts', counts), ('summary_by_seed', seeds),
                          ('summary', summary), ('pool_reps', reps)]:
        save(name+'.csv', records)
    (ROOT/'metadata.json').write_text(json.dumps(metadata, indent=1))
    print('Verified', len(episodes), 'episodes across', len(reps), 'pools')


if __name__ == '__main__':
    main()
