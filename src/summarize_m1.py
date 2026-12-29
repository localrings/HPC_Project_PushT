"""Rebuild matched offline contact accuracies from saved M1 predictions."""
import csv
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "results" / "m1"
HORIZONS = (8, 4, 1)
SEEDS = {"42", "43", "44"}


def matched_events(rows):
    """Align by contact onset. Eight action candidates share one prediction."""
    events = {}
    for row in rows:
        h = int(row["ahead"])
        key = (row["episode"], int(row["t"]) + h)
        group = events.setdefault(key, {}).setdefault((h, row["seed"]), {})
        edge = int(row["edge"])
        if edge in group:
            raise ValueError(f"Repeated candidate at {key}, horizon {h}")
        group[edge] = row

    required = {(h, seed) for h in HORIZONS for seed in SEEDS}
    for key, groups in events.items():
        for candidates in groups.values():
            if set(candidates) != set(range(8)):
                raise ValueError(f"Missing candidate at {key}")
        if set(groups) != required:
            continue
        predictions = {k: v[0] for k, v in groups.items()}
        if len({(r["truth"], r["source"]) for r in predictions.values()}) != 1:
            raise ValueError(f"Inconsistent labels at {key}")
        if all(r["linear"] for r in predictions.values()):
            yield predictions


def summarize(events):
    for h in HORIZONS:
        rows = [event[h, seed] for event in events for seed in sorted(SEEDS)]
        subsets = {
            "all": rows,
            "nearest_wrong": [r for r in rows if r["near"] != r["truth"]],
            "expert": [r for r in rows if r["source"] == "0"],
            "human": [r for r in rows if r["source"] == "1"],
        }
        for label, subset in subsets.items():
            percentages = [
                round(100 * mean(r[m] == r["truth"] for r in subset), 2)
                for m in ("near", "linear", "pred")
            ]
            yield [h, label, len(subset) // len(SEEDS), *percentages]


if __name__ == "__main__":
    with (DATA / "m1.csv").open(newline="") as f:
        events = list(matched_events(csv.DictReader(f)))
    summary = list(summarize(events))
    with (DATA / "matched.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["ahead", "subset", "events", "nearest_pct", "linear_pct", "HSP_pct"])
        writer.writerows(summary)
