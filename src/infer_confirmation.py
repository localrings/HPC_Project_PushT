"""Replay a frozen checkpoint on the archived confirmation scenes."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

import roll
from release import checkpoint
from train import Policy, load

ROOT = Path("results/confirmation")


def policy(ck, device):
    config = ck["config"]
    cls = Policy
    if config["name"] == "SFP2":
        import sfp2
        sfp2.install()
        cls = sfp2.SFP
    elif config["name"] == "S-Discrete":
        from discrete import Discrete
        cls = Discrete
    model = cls(config).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    return model


def manifest(key):
    with zipfile.ZipFile(ROOT / "records.zip") as archive:
        seal = json.loads(archive.read("ready.json"))
        def read(name):
            raw = archive.read(name + ".json")
            if hashlib.sha256(raw).hexdigest() != seal[name]:
                raise ValueError("Invalid manifest " + name)
            return json.loads(raw)
        lock, pool = read("lock"), read("scenes")
    if pool["lock"] != seal["lock"] or len(set(pool["seeds"])) != 200 or len(pool["seeds"]) != 200:
        raise ValueError("Invalid scene pool")
    hashes = {r["run"]: r["sha256"] for r in lock["runs"]}
    if key not in hashes:
        raise ValueError("Choose a run ID from results/confirmation/runs.csv")
    return pool["seeds"], hashes[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Two scenes, five steps only")
    parser.add_argument("--output", type=Path, default=Path("runs/confirmation"))
    args = parser.parse_args()
    key = args.run
    seeds, digest = manifest(key)
    path = args.checkpoint or checkpoint(key)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        parser.error("Checkpoint does not match the frozen run")
    ck = load(path)
    model = policy(ck, args.device)
    if args.smoke:
        _, tracks = roll.run(model, ck["stats"], seeds[:2], limit=5)
        if not np.isfinite(tracks).all():
            raise ValueError("Invalid trajectory")
        print(key, "smoke OK")
        return
    dest = args.output / key
    if Path("results").resolve() in dest.resolve().parents:
        parser.error("Use a fresh directory outside results")
    dest.mkdir(parents=True, exist_ok=False)
    rows, first = [], []
    for rep in range(8 if model.cond else 1):
        for start in (0, 100):
            batch = seeds[start:start+100]
            records, tracks = roll.run(model, ck["stats"], batch, offset=rep, keep=True)
            if [(r["scene"], r["rep"]) for r in records] != [(s, rep) for s in batch]:
                raise ValueError("Scene or draw mismatch")
            for r, track in zip(records, tracks):
                a = track[:r["steps"]]
                if not np.isfinite(a).all() or abs(a[:, 10].max()-r["max_coverage"]) > 1e-7:
                    raise ValueError("Invalid coverage")
            np.savez_compressed(dest / f"{rep}_{start}.npz", records=json.dumps(records), tracks=tracks)
            rows.extend(records)
            if not rep:
                first.append(tracks)
            print(key, len(rows), flush=True)
    roll.savecsv(dest / "test.csv", rows)
    np.savez_compressed(dest / "final_rows.npz", tracks=np.concatenate(first))
    with (ROOT / "runs.csv").open() as f:
        ref = next(r for r in csv.DictReader(f) if r["run"] == key)
    if len(rows) != int(ref["N"]):
        raise ValueError("Unexpected rollout count")
    print("Success", np.mean([r["success"] for r in rows]), "archived", ref["success"])
    with zipfile.ZipFile(ROOT / "records.zip") as archive:
        raw = archive.read(key + "/test.csv")
    if hashlib.sha256(raw).hexdigest() != ref["raw_sha256"]:
        raise ValueError("Archived CSV failed verification")
    saved = list(csv.DictReader(io.StringIO(raw.decode())))
    fields = ("scene", "rep", "steps", "success")
    if len(saved) != len(rows):
        raise ValueError("Reference length mismatch")
    changed = sum(any(int(a[k]) != int(b[k]) for k in fields) for a, b in zip(rows, saved))
    error = max(abs(a["max_coverage"] - float(b["max_coverage"])) for a, b in zip(rows, saved))
    print("Changed scene, draw, step count or success", changed, "max coverage error", error)
    print("Identical CSV", hashlib.sha256((dest / "test.csv").read_bytes()).hexdigest() == ref["raw_sha256"])


if __name__ == "__main__":
    main()
