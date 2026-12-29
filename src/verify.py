"""Verify the archived results and optionally exercise the released policies on CPU."""

from pathlib import Path
import argparse
import csv
import json
import hashlib
import statistics


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    for line in Path("src/config/artifacts.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(sha(Path(name)), digest, name)
    check(
        sha(Path("data/D1.npz")),
        json.loads(Path("data/D1.json").read_text())["sha"],
        "D1",
    )
    scores = {}
    with open("results/episodes.csv") as f:
        for r in csv.DictReader(f):
            k = r["model"]
            pair = int(r["scene"]), int(r["rep"])
            group = scores.setdefault(k, {})
            check(pair in group, False, (k, pair))
            x = float(r["max_coverage"])
            check(int(r["success"]), int(x > 0.95), k)
            check(int(r["severe"]), int(x < 0.8), k)
            group[pair] = r
    with open("results/independent_test.csv") as f:
        models = list(csv.DictReader(f))
    check(set(scores), {r["model"] for r in models}, "models")
    check(len(models), 21, "run count")
    main = []
    for r in models:
        k = r["model"]
        n = 200 if k.startswith(("S-B0_", "S-B_", "SFP2_")) else 1600
        check(int(r["N"]), n, k)
        check(
            set(scores[k]),
            {(i, j) for i in range(710000, 710200) for j in range(n // 200)},
            k,
        )
        for field in ("success", "score", "severe", "max_coverage", "jerk"):
            v = statistics.mean(float(x[field]) for x in scores[k].values())
            check(abs(v - float(r[field])) < 1e-9, True, (k, field))
        near = sum(float(x["max_coverage"]) > .90 for x in scores[k].values())
        check(near / n, float(r["gt90"]), k)
        check(sum(int(x["success"]) for x in scores[k].values()) / near,
              float(r["finish_given90"]), k)
        if k.startswith("S-R_") and not k.endswith("_R2"):
            main.append(float(r["success"]))
    check(len(main), 3, "training seeds")
    print(
        f"{len(models)} runs, {sum(map(len,scores.values()))} episodes. HSP {statistics.mean(main):.2%} ± {statistics.stdev(main):.2%}"
    )


def smoke():
    import numpy as np
    from train import load, Policy, run

    from release import DEFAULT, checkpoint
    for key in DEFAULT:
        path = checkpoint(key)
        ck = load(path)
        net = Policy(ck["config"]).eval()
        net.load_state_dict(ck["model"], strict=True)
        rows, tr = run(net, ck["stats"], [200008], limit=8)
        check(bool(np.isfinite(tr).all()), True, path)
        print(path, ck["tag"], ck["epoch"], rows[0]["steps"], "steps OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    verify()
    if args.smoke:
        smoke()
