"""Recompute the supplementary paired contrasts from physical contacts."""
import csv
import io
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

root = Path("results/confirmation")
arms = ("near", "alternative", "far")
run = "S-R_D1_42_v7"
with zipfile.ZipFile(root / "records.zip") as archive:
    records = csv.DictReader(io.StringIO(archive.read(run + "/test.csv").decode()))
    frozen = {(r["scene"], r["rep"]): r for r in records}
assert len(frozen) == 1600
pairs = defaultdict(dict)
with (root / "intervention_trials.csv").open() as f:
    for r in csv.DictReader(f):
        key = r["scene"], r["rep"]
        assert key in frozen and r["run"] == run and r["arm"] not in pairs[key]
        contacts = list(map(int, r["contacts"].split()))
        assert len(contacts) == min(32, int(r["steps"]) - int(r["trigger"])) > 0
        assert all(-2 <= c < 8 for c in contacts)
        for arm in arms:
            edge = int(r[arm])
            hit = any(contacts[i:i+3] == [edge]*3 for i in range(len(contacts)-2))
            assert 0 <= edge < 8 and int(r["hit_"+arm]) == hit
        pairs[key][r["arm"]] = r

by_scene = defaultdict(list)
for key, trial in pairs.items():
    assert set(trial) == {"free", *arms}
    assert len({tuple(r[k] for k in ("trigger", *arms)) for r in trial.values()}) == 1
    assert all(trial["free"][k] == frozen[key][k] for k in ("score", "success", "steps"))
    by_scene[key[0]].append(trial)

rows = []
for arm in arms:
    for metric in ("hit_"+arm, "success", "score"):
        data = [(mean(float(t["free"][metric]) for t in group),
                 mean(float(t[arm][metric]) for t in group)) for group in by_scene.values()]
        x, y = map(mean, zip(*data))
        rng = random.Random(890)
        n = len(data)
        bs = sorted(sum(b-a for a, b in rng.choices(data, k=n))/n for _ in range(5000))
        rows.append(dict(arm=arm, metric=metric, scenes=n, triggered=len(pairs),
                         total=len(frozen), free=x, forced=y, delta=y-x, lo=bs[125], hi=bs[4874]))

with (root / "intervention.csv").open("w") as f:
    writer = csv.DictWriter(f, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
