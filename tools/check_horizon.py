"""Post-hoc check with common per-pair deadlines, excluding all held edges."""
import csv
from collections import defaultdict
from summarize_decoding import ROOT, save

with (ROOT/'episodes.csv').open() as f:
    rows = list(csv.DictReader(f))
original = {(r['seed'], r['rep'], r['scene']): r for r in rows if r['mode']=='sampling'}
pairs = defaultdict(list)
for r in rows:
    if r['mode']=='shuffle':
        a = original[r['seed'],r['rep'],r['scene']]
        end = int(r['donor_steps'])
        # Success immediately terminates the environment, including at the deadline.
        win = int(a['success']) and int(a['steps']) <= end
        pairs[r['seed'],r['rep']].append((int(win), int(r['success_before_hold'])))
result = []
for (seed,rep), pool in pairs.items():
    assert len(pool)==200
    x,y = map(sum, zip(*pool))
    result.append(dict(seed=seed,rep=rep,n=len(pool),sampling_wins=x,shuffle_wins=y,
                       sampling=x/200,shuffle=y/200,delta_pp=(y-x)/2))
assert len(result)==24
save('matched_horizon.csv',result)
for seed in ('42','43','44','all'):
    group = [r for r in result if seed=='all' or r['seed']==seed]
    print(seed, *(sum(r[k] for r in group) for k in ('n','sampling_wins','shuffle_wins')))
