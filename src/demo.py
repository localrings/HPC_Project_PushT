"""Write one S-R rollout as CSV. Run from the repository root."""

import argparse
import csv
import sys
from release import checkpoint

from train import Policy, load, run
from verify import verify
from contextlib import redirect_stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=int, default=710000)
    parser.add_argument("--rep", type=int, default=0)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        verify()
        ck = load(checkpoint("S-R_D1_42_v7"))
        model = Policy(ck["config"]).eval()
        model.load_state_dict(ck["model"])
        rows, tracks = run(model, ck["stats"], [args.scene], offset=args.rep)
    row = rows[0]
    out = csv.writer(sys.stdout)
    out.writerow(
        [
            "step",
            "planned_edge_0based",
            "action_x",
            "action_y",
            "coverage_after",
            "done",
        ]
    )
    for i, step in enumerate(tracks[0, : row["steps"]]):
        out.writerow([i, int(step[7]), *step[5:7], step[10], int(step[11])])
    print(row, file=sys.stderr)


if __name__ == "__main__":
    main()
