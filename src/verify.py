"""Verify the release offline and optionally exercise both policies on CPU."""

from pathlib import Path
import argparse
import csv
import json
import hashlib
import gzip


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    for line in Path("src/config/artifacts.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(sha(Path(name)), digest, name)
    for name in ["D1", "D2-N", "D2-PR"]:
        p = Path("data", name + ".npz")
        meta = json.loads(p.with_suffix(".json").read_text())
        if not p.exists():
            raw = gzip.decompress(Path(str(p) + ".gz").read_bytes())
            check(hashlib.sha256(raw).hexdigest(), meta["sha"], name)
            with p.open("xb") as f:
                f.write(raw)
        check(sha(p), meta["sha"], name)
    with open("results/paired_success.csv") as f:
        pairs = list(csv.DictReader(f))
    check(
        {(int(r["scene"]), int(r["rep"])) for r in pairs},
        {(i, j) for i in range(710000, 710200) for j in range(8)},
        "scene pairs",
    )
    with open("results/independent_test.csv") as f:
        for row in csv.DictReader(f):
            k = row["model"]
            check(len(pairs), int(row["N"]), k)
            check(sum(int(x[k]) for x in pairs) / len(pairs), float(row["success"]), k)
    print("OK: 3 datasets, 2 checkpoints and 8 independent test results")


def smoke():
    import numpy as np
    from train import load, Policy, run

    for path in sorted(Path("models").glob("*.pt")):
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
