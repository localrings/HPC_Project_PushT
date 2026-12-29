"""Fetch frozen PushT weights and verify them before deserialization."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.request import urlopen

BASE = "https://github.com/localrings/HPC_Project_PushT/releases/download/checkpoints-v1"
DEFAULT = ("S-R_D1_42_v7", "PolicyKD_D1_42_R2")
RELEASE = {
    DEFAULT[0]: Path("models/S-R.pt"),
    DEFAULT[1]: Path("models/Visual-HSP-KD.pt"),
    **{f"SFP2_D1_{s}": Path(f"models/SFP2_D1_{s}.pt") for s in (42, 43, 44)},
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the file before retrying.")


def checkpoint(key):
    if key not in RELEASE:
        return Path("runs") / key / "best_joint.pt"
    path = RELEASE[key]
    with open("results/confirmation/runs.csv", newline="") as f:
        digest = {r["run"]: r["sha256"] for r in csv.DictReader(f)}[key]
    if path.exists():
        verify(path, digest)
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name} from GitHub Releases", file=sys.stderr)
    for attempt in range(3):
        tmp = NamedTemporaryFile(dir=path.parent, delete=False)
        staged = Path(tmp.name)
        try:
            with tmp, urlopen(f"{BASE}/{path.name}", timeout=90) as response:
                shutil.copyfileobj(response, tmp, 1024 * 1024)
            verify(staged, digest)
            staged.replace(path)
            return path
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            staged.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="Run IDs (default: both HSP models)")
    parser.add_argument("--all", action="store_true", help="Include all three SFP seeds")
    args = parser.parse_args()
    if args.all and args.runs:
        parser.error("Choose --all or specific runs")
    if set(args.runs) - RELEASE.keys():
        parser.error("Available runs: " + ", ".join(RELEASE))
    for key in (RELEASE if args.all else args.runs or DEFAULT):
        print(key, checkpoint(key))
