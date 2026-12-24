"""Rebuild D1 from V3 rollouts and the original PushT human archive."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import zarr

from contact_labeling import label
from geometry import geometry

DATA = Path(__file__).resolve().parents[1] / "data"
HUMAN_SHA = "63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9"
CFG = dict(gap=.25, penetration=1., margin=.25, wall=1., stable=3,
           bridge=1, bridge_gap=2., lookahead=30, barrier=3)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def experts(folder):
    seeds = np.loadtxt(DATA / "expert_seeds.txt", dtype=int)
    splits = json.loads((DATA / "expert_splits.json").read_text())
    states, actions, contacts, plans = [], [], [], []
    for seed in seeds:
        with np.load(folder / f"{seed}.npz") as d:
            s = d["state"]
            if (seed != d["seed"] or not d["done"][-1]
                    or not np.array_equal(s[1:], d["next_state"][:-1])):
                raise ValueError(f"Invalid or unsuccessful rollout {seed}")
            states.append(s)
            actions.append(d["action"])
            # Labels use the contact count before each action.
            contacts.append(np.r_[d["reset_contacts"], d["contacts"][:-1]])
            plans.append(d["planned_edge"])
    return prepare(np.concatenate(states), np.concatenate(actions), np.concatenate(contacts),
                   np.cumsum(list(map(len, states))), seeds, splits, np.concatenate(plans))


def humans(path):
    if sha(path) != HUMAN_SHA:
        raise ValueError("Unexpected PushT archive checksum")
    with zarr.ZipStore(str(path), mode="r") as store:
        z = zarr.open_group(store, mode="r", path="pusht/pusht_cchi_v7_replay.zarr")
        ends = z["meta/episode_ends"][:].astype("i8")
        ids = np.random.default_rng(42).permutation(len(ends))
        splits = dict(zip(("train", "val", "test"), np.split(ids, [165, 185])))
        return prepare(z["data/state"][:], z["data/action"][:],
                       z["data/n_contacts"][:].reshape(-1).astype("i8"),
                       ends, -np.arange(1, len(ends)+1), splits)


def prepare(state, action, contacts, ends, groups, splits, plan=None):
    s = state.astype("f4")
    starts = np.r_[0, ends[:-1]]
    ep = np.repeat(np.arange(len(ends)), ends-starts)
    t = np.arange(len(ep)) - starts[ep]
    split = np.full(len(ends), -1, dtype="i1")
    for i, name in enumerate(("train", "val", "test")):
        split[splits[name]] = i
    if np.any(split < 0) or len(ends) != (206 if plan is None else 1000):
        raise ValueError("Unexpected episode split")
    b = geometry(s.astype(float))
    b.update(episode_id=ep, n_contacts=contacts)
    b.update(label(b, **CFG))

    # Clean V1 excludes initial penetration until the first clear frame.
    overlap = b["deep"] | (b["block_wall_gap"] < -CFG["penetration"])
    reset = np.zeros(len(ep), bool)
    for start, end in zip(starts, ends):
        reset[start:end] = np.logical_and.accumulate(overlap[start:end])
    clear = b["contact_distance"].min(axis=1) > CFG["gap"]
    leave = np.zeros_like(reset)
    leave[:-2] = b["stable_contact"][:-2] & (ep[:-2] == ep[2:]) & clear[1:-1] & clear[2:]
    if plan is None:
        edge = b["target_edge"]
        valid = b["target_valid"] & (edge > 0) & ~reset & ~leave
    else:
        edge = plan.astype("i8")
        valid = (edge >= 1) & (edge <= 8) & ~reset
    contact = np.where(b["contact_valid"] & ~reset, b["contact_edge"], -100)
    return dict(episode_id=ep, timestep=t, split_id=split[ep], action=action.astype("f4"),
                observation=np.c_[s[:, :4], np.cos(s[:, 4]), np.sin(s[:, 4])],
                edge_class=np.where(valid, edge-1, -100).astype("i8"), edge_loss_mask=valid,
                delta_loss_mask=(t == 0) | ~reset, lookahead_steps=b["lookahead_steps"],
                leaving_edge=leave, contact_class=contact.astype("i8"),
                source=np.full_like(ep, int(plan is None)), group=groups[ep])


def build(folder, archive, out):
    expert, human = experts(folder), humans(archive)
    human["episode_id"] += expert["episode_id"][-1] + 1
    stats = {}
    for name, key in (("obs", "observation"), ("action", "action")):
        values = [d[key][d["split_id"] == 0].astype(float) for d in (expert, human)]
        weights = [.8, .2]
        mu = sum(w*v.mean(0) for w, v in zip(weights, values))
        std = sum(w*((v-mu)**2).mean(0) for w, v in zip(weights, values))**.5
        stats[name] = dict(mean=mu.tolist(), std=std.tolist())
    z = {k: np.concatenate([expert[k], human[k]]) for k in expert}
    groups = z.pop("group")
    z["episode_ends"] = np.cumsum(np.bincount(z["episode_id"]))
    z["joint_loss_mask"] = z["edge_loss_mask"] & z["delta_loss_mask"]
    z["group"] = groups
    info = {}
    for key in ("action", "observation"):
        r = stats["obs" if key == "observation" else key]
        x = (z[key]-r["mean"])/r["std"]
        info[key] = {str(i): float(abs(x[z["source"] == i]).max()) for i in (0, 1)}
    out.mkdir(parents=True, exist_ok=False)
    path = out / "D1.npz"
    np.savez(path, stats_json=json.dumps(stats), **z)
    meta = dict(sha=sha(path), sources=[], data=info, stats=stats, quotas=[0]*4)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(path, meta["sha"], len(groups), "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.expert, args.human, args.out)
