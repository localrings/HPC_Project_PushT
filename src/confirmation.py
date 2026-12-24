"""Validate archived confirmation scores without running policy inference."""
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path('results/confirmation')


def require(ok, run):
    if not ok:
        raise ValueError(f'Confirmation mismatch: {run}')


def table(f):
    return list(csv.DictReader(io.StringIO(f.decode())))


def validate():
    scores = defaultdict(list)
    chains = {}
    by_scene = {}
    total = 0
    with zipfile.ZipFile(ROOT / 'records.zip') as archive:
        seal = json.loads(archive.read('ready.json'))
        for name in ('lock', 'scenes'):
            require(hashlib.sha256(archive.read(name+'.json')).hexdigest() == seal[name], name)
        pool = json.loads(archive.read('scenes.json'))
        scenes = pool['seeds']
        old = json.loads(Path('src/config/frozen.json').read_text())
        require(pool['lock'] == seal['lock'] and len(set(scenes)) == len(scenes) == 200, 'pool')
        require(set(scenes).isdisjoint(old['expanded'] + old['final']), 'overlap')
        lock = {r['run']: r for r in json.loads(archive.read('lock.json'))['runs']}
        for r in table((ROOT / 'runs.csv').read_bytes()):
            k = r['run']
            require(k not in by_scene and lock[k]['best'] == r['selection'], k)
            require(lock[k]['sha256'] == r['sha256'], k)
            raw = archive.read(k + '/test.csv')
            require(hashlib.sha256(raw).hexdigest() == r['raw_sha256'], k)
            a = table(raw)
            n = 1 if k.startswith(('S-B_', 'S-B0_', 'SFP2_')) else 8
            require(len(a) == int(r['N']) == 200*n, k)
            total += len(a)
            trials = {(int(x['scene']), int(x['rep'])): int(x['success']) for x in a}
            require(set(trials) == {(s, i) for s in scenes for i in range(n)}, k)
            require(all(int(x['success']) == int(float(x['max_coverage']) > .95)
                        and int(x['severe']) == int(float(x['max_coverage']) < .8) for x in a), k)
            by_scene[k] = [mean(trials[s, i] for i in range(n)) for s in sorted(scenes)]
            v = {m: mean(float(x[m]) for x in a if x[m]) for m in
                 ('success', 'score', 'severe', 'jerk', 'max_coverage')}
            v['gt90'] = mean(float(x['max_coverage']) > .9 for x in a)
            v['finish_given90'] = v['success'] / v['gt90']
            require(all(abs(value - float(r[m])) < 1e-9 for m, value in v.items()), k)
            group = k.split('_')[0]
            if '_D2-' in k:
                group = k.split('_')[1]
            elif group == 'S-R' and k.endswith('_R2'):
                group = 'RGB'
            scores[group].append((v['success'], v['finish_given90'], v['jerk']))
            if n == 8:
                events = table(archive.read(k + '/chain.csv'))
                require(len(events) == 200 and {int(x['scene']) for x in events} == set(scenes), k)
                for x in events:
                    hit = trials[int(x['scene']), 0]
                    legal = int(x['events']) > 0 and int(x['events']) == int(x['correct'])
                    require(int(x['rep']) == 0 and hit == int(x['success'])
                            and int(x['legal']) == legal and int(x['joint']) == hit * legal, k)
                chains[k] = [int(x['joint']) for x in events]
                require(abs(mean(chains[k]) - float(r['joint_rep0'])) < 1e-9, k)
    require(len(lock) == 23 and set(lock) == set(by_scene) and total == 24200 and len(chains) == 14, 'scope')
    print('Confirmation verified: 23 checkpoints, 24,200 rollouts, 2,800 first-draw chains.')
    return scores, chains, by_scene


def bootstrap(data):
    import numpy as np
    idx = np.random.default_rng(1901).integers(0, 200, (5000, 200))
    for row in table((ROOT / 'paired.csv').read_bytes()):
        n = int(row['seeds'])
        def values(m):
            prefix = 'PolicyKD_'+m+'_' if m.startswith('D2') else ('S-R' if m == 'RGB' else m)+'_D1_'
            rgb = m in ('RGB', 'PolicyKD', 'D2-N', 'D2-PR')
            keys = sorted(k for k in data if k.startswith(prefix) and k.endswith('R2') == rgb)[:n]
            require(len(keys) == n, prefix)
            return np.mean([data[k] for k in keys], axis=0)
        diff = values(row['treatment']) - values(row['control'])
        ci = np.quantile(diff[idx].mean(axis=1), [.025, .975])
        require(np.allclose([diff.mean(), *ci], [float(row[f]) for f in ('delta','lo','hi')],
                            atol=1e-10, rtol=0), row)
        print(row['treatment'], row['control'], diff.mean(), *ci)


if __name__ == '__main__':
    bootstrap(validate()[2])
