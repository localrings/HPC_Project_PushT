import json, hashlib
from pathlib import Path
import numpy as np
import yaml
import torch
from torch import nn
from torch.nn import functional as F


class Episodes:
    def __init__(self, c, device):
        path = Path(c["data"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == c["sha"]
        d = dict(np.load(path, allow_pickle=False))
        self.stats = json.loads(d["stats_json"].item())
        self.ids = [np.unique(d["episode_id"][d["split_id"] == i]) for i in range(3)]
        self.length = np.diff(np.r_[0, d["episode_ends"]])
        assert np.array_equal(
            d["timestep"] == 0, np.r_[True, np.diff(d["episode_id"]) != 0]
        )
        assert np.array_equal(
            d["joint_loss_mask"], d["edge_loss_mask"] & d["delta_loss_mask"]
        )
        assert np.all(d["edge_class"][~d["edge_loss_mask"]] == -100)

        def norm(key, x):
            s = self.stats[key]
            return (x - np.float32(s["mean"])) / np.float32(s["std"])

        y = norm("action", d["action"])
        prev = np.roll(y, 1, 0)
        first = d["timestep"] == 0
        prev[first] = norm("action", d["observation"][first, :2])
        self.mean = torch.tensor(self.stats["action"]["mean"], device=device)
        self.mask = d["delta_loss_mask"]
        self.starts = np.r_[0, d["episode_ends"][:-1]]
        self.ma_indices = [
            np.flatnonzero(self.mask[i : i + l])
            for i, l in zip(self.starts, self.length)
        ]
        self.scale = torch.tensor(self.stats["action"]["std"], device=device)
        a = dict(
            source=d["source"],
            obs=norm("obs", d["observation"]),
            prev=prev,
            y=y,
            edge=d["edge_class"].astype("i8"),
            ma=d["delta_loss_mask"],
            me=d["edge_loss_mask"],
            t=d["timestep"],
            real=np.ones(len(y), bool),
            lead=d["lookahead_steps"],
            leaving=d["leaving_edge"],
            free=d["contact_class"] == 0,
        )
        self.buf = {}
        for key, x in a.items():
            z = np.zeros(
                (len(self.length), self.length.max(), *x.shape[1:]), dtype=x.dtype
            )
            z[d["episode_id"], d["timestep"]] = x
            self.buf[key] = torch.tensor(z, device=device)
        self.source = d["source"][d["timestep"] == 0]
        self.nact = np.bincount(d["episode_id"], weights=d["delta_loss_mask"]).astype(
            int
        )

    def batch(self, ids, limit=None):
        n = min(self.length[ids].max(), limit or 100000)
        ix = torch.as_tensor(ids, device=self.scale.device)
        return {k: x.index_select(0, ix)[:, :n] for k, x in self.buf.items()}


class Policy(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        a = c["model"]
        D = a["dim"]
        K = a["classes"]
        M = a["hidden"]
        self.cond = c["loss"]["strategy"] != "none"
        self.single = c["arch"] == "S"
        self.init = nn.Parameter(torch.randn(1 if self.single else 2, D) * 0.02)
        self.role = nn.Parameter(torch.randn(3 if self.single else 4, D) * 0.02)
        self.obs = nn.Linear(6, D)
        self.act = nn.Linear(3, D)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    D,
                    a["heads"],
                    a["ff"],
                    a["dropout"],
                    "gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(a["layers"])
            ]
        )
        self.register_buffer(
            "block",
            torch.tensor(
                [[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0]],
                dtype=torch.bool,
            ),
        )
        self.norm = nn.LayerNorm(D)
        self.contact = nn.Linear(D, K)
        self.emb = nn.Embedding(K, a["edge_dim"]) if self.cond else None
        self.register_buffer(
            "freq", torch.pi * 2 ** torch.arange(a["frequencies"], dtype=torch.float)
        )
        width = (
            3
            + (1 if self.single else 2) * D
            + 2 * len(self.freq)
            + (a["edge_dim"] if self.cond else 0)
        )
        self.head = nn.Sequential(
            nn.Linear(width, M), nn.SiLU(), nn.Linear(M, M), nn.SiLU(), nn.Linear(M, 2)
        )

    def reset(self, n):
        return self.init.unsqueeze(0).expand(n, -1, -1)

    def advance(self, h, o, prev, valid, t):
        x = (
            torch.cat(
                (
                    h,
                    self.obs(o)[:, None],
                    self.act(torch.cat((prev, valid.float()[:, None]), -1))[:, None],
                ),
                1,
            )
            + self.role
        )
        for layer in self.layers:
            x = layer(x, src_mask=self.block if self.c["arch"] == "J" else None)
        candidate = self.norm(x[:, : h.shape[1]])
        if self.c["rate"] > 1:
            d = torch.where(
                (t % self.c["rate"] == 0)[:, None], candidate[:, 0], h[:, 0]
            )
            h = torch.stack([d, candidate[:, 1]], 1)
        else:
            h = candidate
        return h, self.contact(h[:, 0]).float()

    def velocity(self, x, t, h, e=None):
        t = t.float().reshape(-1, 1)
        if self.c["arch"] in ("I", "J"):
            h = torch.stack((torch.zeros_like(h[:, 0]), h[:, 1]), 1)
        w = t * self.freq
        fields = [
            x.float(),
            t,
            torch.stack([w.sin(), w.cos()], -1).flatten(1),
            h.flatten(1),
        ]
        if e is not None:
            fields.append(e)
        return self.head(torch.cat(fields, -1)).float()

    def modes(self, x, t, h):
        n = len(x)
        k = len(self.emb.weight)
        return self.velocity(
            x.repeat_interleave(k, 0),
            t.repeat_interleave(k, 0),
            h.repeat_interleave(k, 0),
            self.emb.weight.repeat(n, 1),
        ).reshape(n, k, 2)


def phase(t, f):
    return (
        (t % f["H"]).float().reshape(-1, 1) / f["H"]
        if f["phase"]
        else torch.zeros_like(t, dtype=torch.float).reshape(-1, 1)
    )


def targets(x, y, t, f, r=None, eps=None):
    g = phase(t, f)
    u = f["H"] * (y.float() - x.float())
    if r is None:
        r = torch.rand_like(g)
    if eps is None:
        eps = torch.randn_like(x)
    tau = g + r / f["H"]
    eta = f["sigma0"] * torch.exp(-f["k"] * tau) * eps
    return g, u, x.float() + r * (y - x).float() + eta, tau, u - f["k"] * eta
