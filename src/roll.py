import numpy as np, torch, os, json, csv, time, hashlib
from pathlib import Path
from env import PushTEnv
from pixels import render
from network import scaleprop
from geometry import geometry, V, local, rot

torch.set_num_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
pools = json.loads(Path("src/config/frozen.json").read_text())


def features(states):
    return np.column_stack(
        [states[:, :4], np.cos(states[:, 4]), np.sin(states[:, 4])]
    ).astype("f4")


def savecsv(p, a):
    p = Path(p)
    tmp = p.with_suffix(".writing")
    with open(tmp, "w") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for x in a for k in x)))
        w.writeheader()
        w.writerows(a)
    tmp.replace(p)


def noise(s, r, N=300):
    return (
        np.random.default_rng([50731, int(s), int(r)]).gumbel(size=(N, 8)).astype("f")
    )


def decide(net, h, o, prev, t, gum, mode="main", force=None, pc=None):
    h, l = net.advance(h, o, prev, t > 0, t, pc, mode)
    e = (l + gum if net.cond and mode != "argmax" else l).argmax(-1)
    if force is not None:
        e = torch.where(force >= 0, force, e)
    if mode == "shuffle":
        e = e.roll(1)
    if mode.startswith("fixed"):
        e = torch.full_like(e, int(mode[-1]))
    emb = net.emb(e) if net.cond else None
    if mode == "zero":
        emb = emb * 0
    if mode == "mean":
        emb = net.emb.weight.mean(0).expand_as(emb)
    tau = t.remainder(16).float() / 16 if net.c["flow"]["phase"] else t.float() * 0
    v = net.velocity(prev, tau, h, emb)
    return h, l, e, prev + v / 16


def params(stats, device="cuda"):
    return [
        torch.tensor(stats[k][q], dtype=torch.float32, device=device)
        for k in ("obs", "action")
        for q in ("mean", "std")
    ]


@torch.inference_mode()
def run(
    net, stats, seeds, reps=1, mode="main", legacy=True, limit=300, keep=False, offset=0, decoder=None
):
    dev = net.init.device
    net.eval()
    keys = [(int(s), r) for r in range(offset, offset + reps) for s in seeds]
    n = len(keys)
    env = []
    observ = []
    for s, r in keys:
        z = PushTEnv(legacy=legacy)
        z.seed(s)
        observ.append(z.reset())
        env.append(z)
    raw = np.array(observ)
    om, osd, am, sd = params(stats, dev)
    g = torch.tensor(np.stack([noise(s, r, limit) for s, r in keys], 1), device=dev)
    h = net.reset(n)
    t = torch.zeros(n, dtype=torch.long, device=dev)
    prev = (torch.tensor(raw[:, :2], device=dev, dtype=torch.float) - am) / sd
    pc = torch.full_like(t, -1)
    last = raw[:, :2].copy()
    alive = np.ones(n, bool)
    length = np.zeros(n, int)
    tr = np.zeros((n, limit, 12), float)
    event = np.full(n, -1000)
    target = np.full(n, -1)
    times = np.array(
        [np.random.default_rng([77291, s, r]).integers(32, 81) for s, r in keys]
    )
    angles = np.array(
        [np.random.default_rng([88452, s, r]).uniform(0, 6.283185) for s, r in keys]
    )
    offsets = np.c_[np.cos(angles), np.sin(angles)] * 9
    for i in range(limit):
        if not alive.any():
            break
        state = features(raw)
        vel = (raw[:, :2] - last) * 10
        last = raw[:, :2].copy()
        if net.c["tokens"]:
            rgb = (
                ((torch.as_tensor(state, device=dev) - om) / osd)[:, 2:]
                if net.c["obs"] == "O1"
                else np.stack([render(r, net.c["size"]) for r in state])
            )
            prop = np.c_[raw[:, :2], vel, np.full(n, i > 0)].astype("f")
            inp = (
                torch.as_tensor(rgb, device=dev),
                scaleprop(torch.as_tensor(prop, device=dev)),
            )
        else:
            inp = (torch.as_tensor(state, device=dev) - om) / osd
            if net.c["obs"] == "state8":
                inp = torch.cat(
                    (
                        inp,
                        torch.tensor(
                            np.c_[vel / 100, np.full(n, i > 0)],
                            device=dev,
                            dtype=torch.float,
                        ),
                    ),
                    1,
                )
        o = net.obs(inp)
        force = None
        if mode.startswith("near"):
            d = geometry(raw)["contact_distance"]
            idx = d.argsort(1)
            select = (
                (event < 0)
                & alive
                & (d.min(1) > 0.25)
                & (d.min(1) <= 20)
                & (np.sort(d)[:, 1] <= 45)
            )
            event[select] = i
            target[select] = idx[select, int(mode[-1])]
            force = torch.tensor(np.where(i < event + 12, target, -1), device=dev)
        if i % 32 == 16 and mode.startswith(("reset", "swap")):
            k = int(mode.endswith("m"))
            h = h.clone()
            h[:, k] = net.init[k] if mode.startswith("reset") else h[:, k].roll(1, 0)
        hist = prev
        if mode == "history" and i == 48:
            hist = (
                prev
                + torch.tensor(offsets * (2 / 9), device=dev, dtype=torch.float) / sd
            )
        if decoder is None:
            h, l, e, y = decide(net, h, o, hist, t, g[i], mode, force, pc)
        else:
            h, l, e, y = decoder(net, h, o, hist, t, g[i], pc, i, alive)
        pc = e.detach()
        act = am + sd * y
        if mode == "perturb":
            act += torch.tensor(
                offsets * ((i >= times) & (i < times + 3))[:, None],
                device=dev,
                dtype=torch.float,
            )
        act = act.clamp(0, 512)
        prev = (act - am) / sd
        t += 1
        ae = torch.cat([act, e[:, None]], 1).cpu().numpy()
        assert np.isfinite(ae).all()
        for j in np.flatnonzero(alive):
            z = env[j]
            tr[j, i, :5] = raw[j]
            tr[j, i, 5:8] = ae[j]
            tr[j, i, 8] = z._get_info()["n_contacts"]
            raw[j], rew, done, info = z.step(ae[j, :2].astype(float))
            tr[j, i, 9:] = rew, info["coverage"], done
            alive[j] = not done
            length[j] += 1
    rows = []
    for j, (s, r) in enumerate(keys):
        a = tr[j, : length[j]]
        c = a[:, 10]
        w = a[:, 9]
        row = dict(
            scene=s,
            rep=r,
            mode=mode,
            legacy=legacy,
            steps=int(length[j]),
            success=int(c.max() > 0.95),
            score=float(w.max()),
            max_coverage=float(c.max()),
            final_reward=float(w[-1]),
            final_coverage=float(c[-1]),
        )
        if keep:
            d = geometry(a[:, :5])
            u = d["contact_distance"]
            x, y = np.sort(u, 1)[:, :2].T
            edge = np.where(
                (a[:, 8] > 0)
                & (x <= 0.25)
                & (x >= -1)
                & (y > 0.25)
                & (y - x > 0.25)
                & ~d["inside"]
                & (d["block_wall_gap"] > 1),
                u.argmin(1),
                -1,
            )
            stable = np.flatnonzero(
                (edge[:-2] == edge[1:-1]) & (edge[:-2] == edge[2:]) & (edge[:-2] >= 0)
            )
            row.update(
                first=int(edge[stable[0]]) + 1 if len(stable) else 0,
                switch100=float(np.mean(np.diff(a[:, 7]) != 0) * 100),
                jerk=(
                    float(
                        np.linalg.norm(np.diff(a[:, 5:7], n=3, axis=0), axis=1).mean()
                    )
                    if len(a) > 3
                    else None
                ),
            )
            if event[j] >= 0:
                b = stable[stable >= event[j]]
                hit = b[edge[b] == target[j]]
                row.update(
                    trigger=int(event[j]),
                    target=int(target[j]) + 1,
                    hit32=int(len(hit) > 0 and hit[0] - event[j] <= 32),
                    delay=int(hit[0] - event[j]) if len(hit) else None,
                    post_first=int(edge[b[0]]) + 1 if len(b) else 0,
                )
            if mode == "perturb":
                k = times[j]
                if len(c) > k + 3:
                    base = c[k - 1]
                    v = c[k:]
                    drop = base - v.min()
                    moving = np.linalg.norm(np.diff(a[k:, 0:2], axis=0), axis=1) > 1
                    b = np.flatnonzero(
                        (v[3:-2] >= base - 0.01) & moving[3:-1] & moving[4:]
                    )
                    row.update(
                        trigger=int(k),
                        drop=float(max(drop, 0)),
                        recover_steps=int(b[0] + 3) if len(b) else None,
                        recovered=int(len(b) > 0),
                        regain=float(v[-1] - v.min()),
                    )
        row.update(severe=int(c.max() < 0.8))
        rows.append(row)
    return rows, tr


def summary(rows):
    return {
        k: np.mean([x[k] for x in rows])
        for k in ["success", "score", "max_coverage", "final_reward"]
    } | dict(
        success_steps=(
            np.mean([x["steps"] for x in rows if x["success"]])
            if any(x["success"] for x in rows)
            else None
        )
    )
