from network import *
from loss import objective
from roll import *


def base_config(name, seed=42, data="D1", epochs=100):
    c = yaml.safe_load(Path("src/config/base.yaml").read_text())
    arch = name.split("-")[0]
    rate = int(arch[-1]) if arch.startswith("MR") else 1
    if rate > 1 or arch in ("JP", "J8"):
        arch = "J"
    meta = json.loads(Path("data/" + data + ".json").read_text())
    c.update(
        name=name,
        arch=arch,
        rate=rate,
        ar=name.endswith("-R"),
        K=8 if name == "J8-R" else 4,
        weight=0.1,
        seed=seed,
        dataset=data,
        data="data/" + data + ".npz",
        sha=meta["sha"],
        quota=meta["quotas"],
    )
    c["sampling"] = dict(expert=128986, human=32246)
    c["train"]["epochs"] = epochs
    c["flow"]["phase"] = name in ["J-P", "JP-R"]
    c["loss"].update(
        edge_weight=0 if arch == "B0" else 0.2,
        strategy=(
            "none" if arch in ["B0", "B"] else "soft" if arch == "F" else "marginalize"
        ),
        alpha=0.0,
    )
    c["eval"].update(
        decode="categorical" if c["loss"]["strategy"] != "none" else "deterministic",
        test=[710000, 710199],
        generation=[50731, "scene", "rep"],
        dev_reps=8,
        test_reps=8,
    )
    return c


import yaml, random, sys, math, copy
from collections import Counter


def config(name, seed=42, data="D1", epochs=100, obs="state6"):
    base = name.split(":")[0]
    arch = {
        "I-MR2": "I-R",
        "I-MR2-CF": "I-R",
        "J-CF": "J-R",
        "MR2-CF": "MR2-R",
        "MR2-P": "MR2-R",
        "Soft-Grad": "F-R",
        "Mix-Detach": "H-R",
        "U-Latent": "H-R",
    }.get(base, base)
    c = base_config(arch, seed, data, epochs)
    if base in ["I-MR2", "I-MR2-CF"]:
        c["rate"] = 2
    if base == "MR2-P":
        c["flow"]["phase"] = True
    if base == "U-Latent":
        c["loss"]["edge_weight"] = 0.0
    if obs.endswith("_pose"):
        c.update(pose=True, pose_mse_weight=0.1)
    c.update(
        name=name,
        cf=base.endswith("-CF"),
        ss=0.1 if ":SS10" in name else 0.3 if ":SS30" in name else 0.0,
        null=":NULL" in name,
        softgrad=base == "Soft-Grad",
        mixdetach=base == "Mix-Detach",
        latent=base == "U-Latent",
        obs=obs,
        tokens=4 if obs == "cnn4" else 16 if obs.startswith("cnn") else 0,
        size=192 if "192" in obs else 128,
        ema=0.999,
    )
    c["eval"].update(
        dev="src/config/frozen.json:expanded",
        dev_reps=8,
        test=[710000, 710199],
        selection="max success within .01 of best score over raw+EMA; break ties by score, then earlier epoch, raw first",
    )
    if obs in ("O1", "R1", "R2", "H1", "H2"):
        c.update(
            tokens=64 if obs in ("R2", "H2") else 16,
            history_drop=0.3 if obs in ("H1", "H2") else 0.0,
        )
        if obs in ("R2", "H2"):
            from visual import SHA

            c.update(imagenet=SHA, backbone_lr=3e-5, bn_stats="frozen")
    return c


def sample(ds, c, ep):
    ids = ds.ids[0]
    rng = np.random.default_rng([c["seed"], ep])
    pairs = []

    def draw(src, count):
        if not count:
            return
        arr = ids[ds.source[ids] == src]
        assert len(arr)
        gen = np.random.default_rng(
            [c["seed"], ep if src == 1 or c["dataset"] == "D1" else (ep + 1) // 2, src]
        )
        if src != 1 and c["dataset"] != "D1" and ep % 2 == 0:
            # complementary half of a deterministic permutation
            arr = gen.permutation(arr)[::-1]
            first = True
        else:
            first = False
        while count:
            for i in (arr if first else gen.permutation(arr)):
                n = min(count, ds.nact[i])
                count -= n
                if n:
                    pairs.append((int(i), int(ds.ma_indices[i][n - 1]) + 1, int(n)))
                if not count:
                    return
            first = False

    draw(1, 32246)
    if c["dataset"] == "D1":
        draw(0, 128986)
    else:
        draw(0, 64493)
        qs = [q // 2 for q in c["quota"]]
        for j, n in enumerate(qs):
            draw(2 + j, n)
    rng.shuffle(pairs)

    def arrange(order):
        groups = [order[j : j + 32] for j in range(0, len(order), 32)]
        return groups, sum((max(r[1] for r in b) + 31) // 32 for b in groups)

    groups, num = arrange(sorted(pairs, key=lambda r: r[1] // 48))
    if c["dataset"] != "D1":
        target = json.loads(Path("src/config/updates42.json").read_text())[
            (ep - 1) % 100
        ]
        if num < target:
            for width in [64, 96, 128, 192, 320]:
                groups, num = arrange(sorted(pairs, key=lambda r: r[1] // width))
                if num >= target:
                    break
        if c["dataset"] == "D2-PR":
            num -= sum(
                1
                for batch in groups
                for off in range(0, max(x[1] for x in batch), 32)
                if not supervised(ds, batch, off)
            )
        assert num >= target
    else:
        target = num
    rng.shuffle(groups)
    return groups, num, target


def supervised(ds, batch, off):
    return any(
        np.any((ds.ma_indices[j] >= off) & (ds.ma_indices[j] < min(l, off + 32)))
        for j, l, _ in batch
    )


def block(ds, rows):
    ix = [r[0] for r in rows]
    b = ds.batch(ix, max(r[1] for r in rows))
    ok = b["t"] < torch.tensor([r[1] for r in rows], device=ds.scale.device)[:, None]
    for k in ("real", "me", "ma"):
        b[k] &= ok
    return b


def ar(net, ds, b, h0, hs, K):
    legal = (
        (b["ma"] & b["real"]) if net.c["latent"] else (b["ma"] & b["me"] & b["real"])
    )
    if legal.size(1) < K:
        return None
    mask = legal.unfold(1, K, 1).all(-1)
    start = (torch.rand_like(mask, dtype=torch.float).masked_fill(~mask, -1)).argmax(1)
    ix = mask.any(1).nonzero().flatten()
    if not len(ix):
        return None
    j = start[ix]
    h = torch.cat([h0[:, None], hs[:, :-1]], 1)[ix, j].detach()
    a = b["prev"][ix, j]
    cost = 0.0
    for k in range(K):
        i = j + k
        t = b["t"][ix, i]
        h, _ = net.advance(h, b["z"][ix, i], a, t > 0, t, b["pc"][ix, i])
        if net.c["latent"]:
            logits = _
            emb = net.emb(
                (
                    logits.detach() - torch.empty_like(logits).exponential_().log()
                ).argmax(1)
            )
        else:
            emb = net.emb(b["edge"][ix, i]) if net.cond else None
        v = net.velocity(a, phase(t, net.c["flow"]), h, emb)
        a = ((ds.mean + ds.scale * (a + v / 16)).clamp(0, 512) - ds.mean) / ds.scale
        if k:
            cost = cost + (a - b["y"][ix, i]).square().mean(-1) * 256
    return cost.mean() / (K - 1), torch.stack(
        [b["t"][ix, j].long(), b["source"][ix, j].long(), j], 1
    )


def train_epoch(net, ds, opt, ep, smoke=False, ema=None):
    ds.wait = 0.0
    ds.encoded = 0
    c = net.c
    net.train()
    groups, num, target = sample(ds, c, 1 + (ep - 1) % 100)
    stats = torch.zeros(8, device=net.init.device)
    gn = []
    starts = []
    compute = real = windows = step = cnt = 0
    maxgrad = 0
    exposure = Counter()
    hum = Counter()
    switch = {}
    t0 = time.time()
    for batch in groups:
        for i, _, n in batch:
            exposure[str(ds.source[i])] += n
            if ds.source[i] == 1:
                hum[i] += 1
        b = block(ds, batch)
        B, T = b["t"].shape
        h = net.reset(B)
        pc = torch.full((B,), -1, device=net.init.device, dtype=torch.long)
        real += int(b["real"].sum())
        compute += B * T
        if c["rate"] > 1:
            label = b["me"] & b["real"]
            v = label[:, 1:] & label[:, :-1] & (b["t"][:, 1:] % c["rate"] != 0)
            switch["pairs"] = switch.get("pairs", 0) + int(v.sum())
            switch["changed"] = switch.get("changed", 0) + int(
                (v & (b["edge"][:, 1:] != b["edge"][:, :-1])).sum()
            )
        for off in range(0, T, 32):
            sub = {k: x[:, off : off + 32] for k, x in b.items()}
            L = sub["t"].size(1)
            if c["dataset"] == "D2-PR" and not supervised(ds, batch, off):
                assert not sub["ma"].any() and not sub["me"].any()
                with torch.no_grad(), torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=net.init.is_cuda
                ):
                    encode(net, ds, sub)
                    h, _, _, pc = unroll(net, sub, h, pc)
                continue
            if not cnt or (cnt * target) // num != ((cnt - 1) * target) // num:
                opt.zero_grad(set_to_none=True)
            h0 = h
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=net.init.is_cuda):
                encode(net, ds, sub)
                h, z, l, pc = unroll(net, sub, h, pc)
                if c["latent"]:
                    sub["me"] = torch.zeros_like(sub["me"])
                loss, vec = objective(net, sub, z, l)
                if c.get("pose", False):
                    valid_pose = sub["real"] & sub["ma"]
                    pred = net.pose_head(sub["z"][:, :, :-1].flatten(2)[valid_pose])
                    loss = (
                        loss
                        + 0.1
                        * (pred.float() - sub["obs"][:, :, 2:][valid_pose])
                        .square()
                        .mean()
                    )
                extra = ar(net, ds, sub, h0, z, c["K"]) if c["ar"] else None
            windows += int(sub["real"].any(1).sum())
            h = h.detach()
            stats[:5] += vec
            if extra is not None:
                value, idx = extra
                loss = loss + 0.1 * value
                starts.append(idx)
                stats[5] += value.detach() * len(idx)
            stats[6] += loss.detach()
            stats[7] += 1
            factor = math.ceil(((cnt * target) // num + 1) * num / target) - math.ceil(
                ((cnt * target) // num) * num / target
            )
            (loss / factor).backward()
            cnt += 1
            if cnt * target // num != (cnt - 1) * target // num:
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                gn.append(norm.detach())
                opt.step()
                step += 1
                if ema is not None:
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            list(ema.parameters()), list(net.parameters()), 0.001
                        )
                if not smoke and (step == 1 or step % 100 == 0):
                    print("epoch", ep, "step", step, float(loss.detach()), flush=True)
            if smoke and step >= 2:
                break
        if smoke and step >= 2:
            break
    if not smoke:
        assert step == target and int(stats[3]) == 161232 and exposure["1"] == 32246, (
            step,
            target,
            stats,
            exposure,
        )
    dist = torch.cat(starts).cpu().numpy() if starts else np.empty((0, 3), int)
    lg, lf, ce, na, ne, aux, tot, ct = stats.tolist()
    g = torch.stack(gn)
    return dict(
        data_wait=ds.wait,
        encoded=ds.encoded,
        epoch=ep,
        updates=step,
        blocks=cnt,
        actions=na,
        edges=ne,
        grid=lg / max(na, 1),
        ce=ce / max(ne, 1),
        ar=aux / max(1, len(dist)),
        loss=tot / ct,
        grad=float(g.mean()),
        grad_max=float(g.max()),
        real=real,
        frames=compute,
        ar_frames=len(dist) * c["K"],
        ar_fraction=len(dist) / max(1, windows),
        ar_start=np.bincount(dist[:, 0]).tolist(),
        ar_offset=np.bincount(dist[:, 2]).tolist(),
        ar_source=np.bincount(dist[:, 1]).tolist(),
        samples=dict(exposure),
        human_draws=sum(hum.values()),
        human_repeats=sum(hum.values()) - len(hum),
        human_counts=dict(hum),
        switch=switch,
        seconds=time.time() - t0,
    )


def setup(c, dev="cuda"):
    seed = c["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    ds = Episodes(c, dev)
    net = Policy(c).to(dev)
    opt = torch.optim.AdamW(
        net.parameters(), lr=3e-4, weight_decay=1e-4, fused=dev == "cuda"
    )
    if "imagenet" in c:
        net.obs.cnn.initialize()
        opt = torch.optim.AdamW(
            [
                dict(params=net.obs.cnn.parameters(), lr=c["backbone_lr"]),
                dict(
                    params=[
                        p
                        for k, p in net.named_parameters()
                        if not k.startswith("obs.cnn.")
                    ]
                ),
            ],
            lr=3e-4,
            weight_decay=1e-4,
            fused=dev == "cuda",
        )
    return ds, net, opt
