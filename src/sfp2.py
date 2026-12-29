"""SFP action imitation with stabilized conditional flow and official velocity network."""

from engine import *
import engine, train as fit, roll, evaluate as evaluate6

path = Path("src/sfp_upstream.py")
if (
    not path.exists()
    or hashlib.sha256(path.read_bytes()).hexdigest()
    != "ffe9227db51d596e356541a10e619978ed09062e7afad581b4e426bafe2a4664"
):
    raise RuntimeError(
        "Download the pinned SFP network as described in README.md#adapted-sfp"
    )
from sfp_upstream import ConditionalUnet1D


def config(name, seed, d, epochs, obs):
    assert (name, d, obs) == ("SFP2", "D1", "state6")
    c = engine.config("B0-R", seed, d, epochs, obs)
    c.update(
        name=name,
        arch="SFP2",
        ar=False,
        weight=0.0,
        K=0,
        model=dict(input_dim=2, global_cond_dim=12, fc_timesteps=1),
        chunk=8,
        obs_history=2,
        reference="ea08aa9bf24fe9960abc85d5ed69023ce7a91cc8",
    )
    c["flow"] = dict(
        H=14,
        sigma0=0.4,
        k=10.0,
        phase=True,
        time_scale=100.0,
        normalization="train_minmax",
    )
    c["train"].update(batch="equal segments per update", tbptt=None)
    return c


class MinMaxEpisodes(Episodes):
    def __init__(self, c, device):
        super().__init__(c, device)
        data = np.load(c["data"])
        tr = data["split_id"] == 0
        for key, field, entries in [
            ("obs", "observation", ["obs"]),
            ("action", "action", ["prev", "y"]),
        ]:
            x = data[field][tr].astype("f8")
            lo = x.min(0)
            hi = x.max(0)
            mid = (lo + hi) / 2
            scale = (hi - lo) / 2
            assert (scale > 0).all()
            old = self.stats[key]
            tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
            for f in entries:
                self.buf[f] = (
                    self.buf[f] * tensor(old["std"]) + tensor(old["mean"]) - tensor(mid)
                ) / tensor(scale)
            self.stats[key] = dict(mean=mid.tolist(), std=scale.tolist())
        self.mean = tensor(mid)
        self.scale = tensor(scale)
        assert torch.isfinite(self.buf["obs"]).all()


class SFP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.cond = False
        self.single = True
        self.cf = False
        self.net = ConditionalUnet1D(**c["model"])
        self.obs = nn.Identity()
        self.register_buffer("init", torch.zeros(1, 18))

    def reset(self, n):
        return self.init.expand(n, -1)

    def advance(self, h, o, prev, valid, t, pc=None, mode=""):
        last = torch.where(valid[:, None], h[:, :6], o)
        cond = torch.where((t % 8 == 0)[:, None], torch.cat([last, o], 1), h[:, 6:])
        return torch.cat([o, cond], 1), o.new_zeros(len(o), 8)

    def velocity(self, x, t, h, e=None):
        return self.net(x[:, None], 100 * t.reshape(-1), h[:, 6:])[:, 0].float()


def decide(net, h, o, prev, t, gum, mode="main", force=None, pc=None):
    h, l = net.advance(h, o, prev, t > 0, t)
    return (
        h,
        l,
        torch.full_like(t, -1),
        prev + net.velocity(prev, t.remainder(8).float() / 14, h) / 14,
    )


def epoch(net, ds, opt, ep, smoke=False, ema=None):
    t0 = time.time()
    net.train()
    groups, _, steps = sample(ds, net.c, ep)
    # Every valid segment is a target once per draw. Restrict conditioning to the same continuous valid run.
    items = []
    human = 0
    for batch in groups:
        for j, _, n in batch:
            ix = ds.ma_indices[j][:n]
            start = np.maximum.accumulate(np.where(np.diff(ix, prepend=-2) > 1, ix, 0))
            items.append(np.stack([np.full(n, j), ix, np.minimum(13, ix - start)], 1))
            if ds.source[j] == 1:
                human += n
    idx = np.concatenate(items)
    assert len(idx) == 161232 and human == 32246
    dev = ds.scale.device
    ix = torch.as_tensor(idx, device=dev)[torch.randperm(len(idx), device=dev)]
    losses = []
    buf = ds.buf
    for i, q in enumerate(torch.tensor_split(ix, steps)):
        j, t, w = q.T
        lag = (torch.rand(len(q), device=dev) * (w + 1)).long()
        a = t - lag
        cond = torch.cat([buf["obs"][j, (a - 1).clamp_min(0)], buf["obs"][j, a]], 1)
        x = buf["prev"][j, t]
        delta = buf["y"][j, t] - x
        u = torch.rand_like(x[:, :1])
        tau = (lag[:, None] + u) / 14
        eta = 0.4 * (-10 * tau).exp() * torch.randn_like(x)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            pred = net.net((x + delta * u + eta)[:, None], 100 * tau[:, 0], cond)[
                :, 0
            ].float()
            loss = (pred - (14 * delta - 10 * eta)).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(net.parameters()), 0.001
                )
        losses.append(loss.detach())
        if i % 100 == 0:
            print("epoch", ep, "step", i + 1, float(loss.detach()), flush=True)
        if smoke:
            break
    return dict(
        epoch=ep,
        updates=len(losses),
        actions=len(idx) if not smoke else len(q),
        human=human,
        loss=float(torch.stack(losses).mean()),
        seconds=time.time() - t0,
    )


def install():
    engine.Episodes = MinMaxEpisodes
    engine.Policy = SFP
    fit.config = config
    fit.train_epoch = epoch
    roll.decide = decide
    evaluate6.Policy = SFP
    evaluate6.decide = decide


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["train", "test"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    install()
    key = f"SFP2_D1_{args.seed}"
    if args.task == "train":
        fit.main(key, "SFP2", "D1", args.seed, 100, "state6", "train")
    else:
        evaluate6.main(key, "test")
