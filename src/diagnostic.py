from engine import *
from geometry import geometry


def cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    return float(
        np.linalg.norm(x.T @ y) ** 2
        / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y) + 1e-12)
    )


def targets(ds, b, ix):
    o = (
        b["obs"].cpu().numpy() * np.array(ds.stats["obs"]["std"])
        + ds.stats["obs"]["mean"]
    )
    raw = np.concatenate((o[:, :, :4], np.arctan2(o[:, :, 5:], o[:, :, 4:5])), axis=2)
    e = geometry(raw.reshape(-1, 5))["contact_distance"]
    a, c = np.sort(e)[:, :2].T
    edge = np.where((a <= 0.25) & (a >= -1) & (c > 0.25), e.argmin(1), -1).reshape(
        o.shape[:2]
    )
    nxt = np.full_like(edge, -1)
    for i, n in enumerate(ds.length[ix]):
        edge[i, n:] = -1
        for j in range(n - 3, -1, -1):
            nxt[i, j] = (
                edge[i, j]
                if edge[i, j] == edge[i, j + 1] == edge[i, j + 2] and edge[i, j] >= 0
                else nxt[i, j + 1]
            )
    labels = {"next_stable_geometry": nxt, "planned": b["edge"].cpu().numpy()}
    for k in [0, 4, 8, 16, 32]:
        v = np.full_like(edge, -1)
        v[:, : edge.shape[1] - k] = edge[:, k:]
        labels["geometry_" + str(k)] = v
    return labels


@torch.inference_mode()
def analyze(net, p):
    ds = Episodes(net.c, "cuda")
    records = []
    off = []
    corr = []
    for split in [0, 1]:
        for start in range(0, len(ds.ids[split]), 16):
            ix = ds.ids[split][start : start + 16]
            b = ds.batch(ix)
            B, T = b["real"].shape
            zs = []
            for q in range(0, T, 16):
                sub = {k: x[:, q : q + 16] for k, x in b.items()}
                encode(net, ds, sub)
                zs.append(sub["z"])
            b["z"] = torch.cat(zs, 1)
            h = net.reset(B)
            _, hs, ls, _ = unroll(net, b, h, torch.full((B,), -1, device="cuda"))
            mask = b["real"] & b["ma"]
            a = mask.cpu().numpy()
            obs = b["z"].mean(2) if net.c["tokens"] else b["obs"]
            labels = targets(ds, b, ix)
            records.append(
                dict(
                    split=np.full(a.sum(), split),
                    t=b["t"][mask].cpu().numpy(),
                    obs=obs[mask].cpu().numpy(),
                    h=hs[mask].cpu().numpy(),
                    delta=((b["y"] - b["prev"])[mask] * ds.scale).cpu().numpy(),
                    **{k: v[a] for k, v in labels.items()}
                )
            )
            if not split:
                continue
            for j, n in enumerate(ds.length[ix]):
                for state in range(hs.size(2)):
                    x = hs[j, :n, state].cpu().numpy()
                    x = x - x.mean(0)
                    for lag in [1, 2, 4, 8, 16, 32]:
                        if lag < n:
                            corr.append(
                                dict(
                                    id=ix[j],
                                    state=state,
                                    lag=lag,
                                    value=(x[:-lag] * x[lag:]).sum()
                                    / (
                                        np.linalg.norm(x[:-lag])
                                        * np.linalg.norm(x[lag:])
                                        + 1e-9
                                    ),
                                )
                            )
            if T < 64:
                continue
            legal = b["ma"] & b["me"] & b["real"]
            r, j = legal.unfold(1, 64, 16).all(-1).nonzero(as_tuple=True)
            j = j * 16
            if not len(r):
                continue
            gum = torch.tensor(
                np.stack(
                    [noise(ix[q], k, 64) for q, k in zip(r.tolist(), j.tolist())], 1
                ),
                device="cuda",
            )
            for mode in ["teacher", "action", "discrete", "joint"]:
                h = torch.where(
                    (j == 0)[:, None, None],
                    net.reset(len(r)),
                    hs[r, (j - 1).clamp_min(0)],
                )
                prev = b["prev"][r, j]
                pc = b["pc"][r, j]
                for k in range(64):
                    idx = j + k
                    t = b["t"][r, idx]
                    if mode in ["teacher", "discrete"]:
                        prev = b["prev"][r, idx]
                    h, l = net.advance(h, b["z"][r, idx], prev, t > 0, t, pc)
                    pc = (
                        (l + gum[k]).argmax(1)
                        if mode in ["discrete", "joint"] or net.c["latent"]
                        else b["edge"][r, idx]
                    )
                    v = net.velocity(prev, phase(t, net.c["flow"]), h, net.emb(pc))
                    prev = (
                        (ds.mean + ds.scale * (prev + v / 16)).clamp(0, 512) - ds.mean
                    ) / ds.scale
                    if k + 1 in (1, 2, 4, 8, 16, 32, 64):
                        err = ((prev - b["y"][r, idx]) * ds.scale).norm(dim=1)
                        off.append(
                            dict(
                                mode=mode, step=k + 1, n=len(err), px=float(err.mean())
                            )
                        )
    savecsv(p / "offline.csv", off)
    savecsv(p / "autocorr.csv", corr)
    z = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    val = z["split"] == 1
    hs = z["h"]
    xs = {"observation": z["obs"]}
    rows = []
    if hs.shape[1] == 2:
        for label, mask in [
            ("all", val),
            ("write", val & (z["t"] % net.c["rate"] == 0)),
        ]:
            rows.append(
                dict(
                    feature=label,
                    target="cka",
                    value=cka(hs[mask, 0], hs[mask, 1]),
                    n=mask.sum(),
                )
            )
    for i in range(hs.shape[1]):
        s = "h" if net.single else "dm"[i]
        xs[s] = hs[:, i]
        xs["obs+" + s] = np.c_[z["obs"], hs[:, i]]
    for label, x in xs.items():
        for k in ["delta", *labels]:
            ok = np.ones(len(x), bool) if k == "delta" else z[k] >= 0
            tr = ok & ~val
            te = ok & val
            if not te.any() or not tr.any():
                continue
            y = z[k] if k == "delta" else np.eye(8)[z[k].clip(0)]
            u = x[tr].mean(0)
            v = y[tr].mean(0)
            q = x[tr] - u
            w = np.linalg.solve(
                q.T @ q + np.eye(q.shape[1]) * len(q) * 0.001, q.T @ (y[tr] - v)
            )
            pred = (x[te] - u) @ w + v
            score = (
                1 - ((pred - y[te]) ** 2).sum() / ((y[te] - y[te].mean(0)) ** 2).sum()
                if k == "delta"
                else (pred.argmax(1) == z[k][te]).mean()
            )
            rows.append(dict(feature=label, target=k, value=float(score), n=te.sum()))
    savecsv(p / "probes.csv", rows)
