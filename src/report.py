"""Rebuild the headline comparison from per-episode CSVs, using only the standard library."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import csv
from verify import verify
from confirmation import validate

DISPLAY = {
    "S-B0": "Continuous",
    "S-B": "Continuous + Edge Supervision",
    "SFP2": "Streaming Flow Policy (adapted)",
    "S-Discrete": "Fully Discrete",
    "S-R": "HSP",
    "D2-N": "Visual HSP + Distillation (D2-N)",
    "D2-PR": "Visual HSP + Distillation (D2-PR)",
    "RGB": "Visual HSP",
    "PolicyKD": "Visual HSP + Distillation",
}


def rows(name):
    with open(f"results/{name}.csv") as f:
        yield from csv.DictReader(f)


def group(name):
    return "RGB" if name.startswith("S-R_") and name.endswith("_R2") else name.split("_")[0]


def main():
    verify()
    by_run = defaultdict(list)
    for r in rows("episodes"):
        by_run[r["model"]].append(r)
    stats = defaultdict(list)
    for run, data in by_run.items():
        success = sum(int(r["success"]) for r in data)
        near = sum(float(r["max_coverage"]) > .9 for r in data)
        stats[group(run)].append([success / len(data), success / near,
                                  mean(float(r["jerk"]) for r in data)])
    for key, data in stats.items():
        assert len(data) == 3
        s, _, jerk = zip(*data)
        print(f"{DISPLAY[key]:32} success {mean(s):.2%} ± {stdev(s):.2%}   jerk {mean(jerk):.3f}")

    joint = defaultdict(list)
    for r in rows("contact_events"):
        assert int(r["rep"]) == 0
        joint[r["run"]].append(int(r["joint"]))
    for r in rows("chain"):
        a = joint[r["run"]]
        assert len(a) == 200 and abs(mean(a) - float(r["joint"])) < 1e-9

    trials = defaultdict(dict)
    for r in rows("intervention_trials"):
        if int(r["trigger"]) >= 0:
            trials[r["scene"], r["rep"]][r["arm"]] = r
    assert len(trials) == 789
    for arm in ["free", "alternative"]:
        scene = defaultdict(list)
        for (s, _), trial in trials.items():
            scene[s].append(int(trial[arm]["hit_alternative"]))
        print(arm, "target hit", format(mean(map(mean, scene.values())), ".2%"))

    stats, joint, _ = validate()
    for key, data in stats.items():
        s = [a[0] for a in data]
        spread = f" ± {stdev(s):.2%}" if len(s) > 1 else " (seed 42 only)"
        print(f"{DISPLAY[key]:36} {mean(s):.2%}{spread}")

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="338" viewBox="0 0 980 338">',
           '<rect width="980" height="338" rx="18" fill="#102035"/>',
           '<g font-family="Arial, sans-serif" font-size="19" fill="#ecf4ff">']
    for i, name in enumerate(["Task success", "Finish after 90%", "Joint chain success"]):
        y = 86 + 90*i
        svg.append(f'<text x="30" y="{y+17}">{name}</text>')
        for j, (m, color) in enumerate([("S-Discrete", "#74adff"), ("S-R", "#45dba4")]):
            if i == 2:
                value = mean(mean(a) for k, a in joint.items() if '_D1_' in k and group(k) == m)
            else:
                value = mean(r[i] for r in stats[m])
            if not i:
                svg.append(f'<text x="{265+j*210}" y="40" fill="{color}" font-weight="bold">{DISPLAY[m]}</text>')
            yy = y + 29*j
            svg.append(f'<rect x="265" y="{yy-14}" rx="5" width="{value*570:.3f}" height="17" fill="{color}"/>')
            svg.append(f'<text x="945" y="{yy+1}" text-anchor="end" fill="{color}">{value:.2%}</text>')
    Path("docs/comparison.svg").write_text("\n".join(svg + ["</g></svg>"]) + "\n")


if __name__ == "__main__":
    main()
