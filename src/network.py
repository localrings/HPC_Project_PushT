import numpy as np, torch, json, math
from torch import nn
from pathlib import Path
from core import Policy as Base, Episodes as Data, phase
from pixels import proprio


class StateEncoder(nn.Linear):
    def forward(self, x):
        return super().forward(x).unsqueeze(1)


class ProprioceptionEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(5, 128), nn.SiLU(), nn.Linear(128, 256))

    def forward(self, x):
        return super().forward(x).unsqueeze(1)


class LightweightCNNEncoder(nn.Module):
    def __init__(self, n):
        super().__init__()
        k = math.isqrt(n)
        assert k * k == n
        ch = 3
        layers = []
        for b, s in zip([32, 64, 96, 128], [2, 2, 2, 1]):
            layers.extend([nn.Conv2d(ch, b, 3, s, 1), nn.GroupNorm(8, b), nn.SiLU()])
            ch = b
        self.cnn = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(k)).to(
            memory_format=torch.channels_last
        )
        self.proj = nn.Linear(128, 256)
        self.pos = nn.Parameter(0.02 * torch.randn(k, k, 256))
        self.pro = ProprioceptionEncoder()

    def forward(self, x):
        rgb, prop = x
        z = self.cnn(rgb.permute(0, 3, 1, 2).float() / 255.0)
        return torch.cat(
            (
                self.proj(z.flatten(2).transpose(1, 2)) + self.pos.flatten(0, 1),
                self.pro(prop),
            ),
            1,
        )


def visionpath(c):
    return Path("data/vision", c["dataset"] + "_" + str(c["size"]))


def scaleprop(x):
    return torch.cat(((x[..., :2] - 256) / 128, x[..., 2:4] / 100, x[..., 4:]), -1)


class Episodes(Data):
    def __init__(self, c, device):
        super().__init__(c, device)
        self.cfg = c
        self.wait = 0.0
        self.encoded = 0
        if c["obs"] == "state6":
            return
        a = np.load(c["data"])
        p = proprio(a["observation"], a["timestep"])
        self.buf["prop"] = torch.zeros((*self.buf["t"].shape, 5), device=device)
        self.buf["prop"][self.buf["real"]] = scaleprop(
            torch.as_tensor(p, device=device)
        )
        if c["tokens"] and c["obs"] != "O1":
            f = visionpath(c)
            meta = json.load(open(f / "accepted.json"))
            assert meta["source"] == c["sha"]
            self.rgb = np.load(f / "rgb.npy", mmap_mode="r")
            assert self.rgb.shape == (len(p), c["size"], c["size"], 3)

    def batch(self, ids, limit=None):
        b = super().batch(ids, limit)
        if self.cfg["tokens"]:
            b["index"] = np.minimum(
                self.starts[ids, None] + np.arange(b["t"].shape[1]),
                (self.starts[ids] + self.length[ids] - 1)[:, None],
            )
        return b


class Policy(Base):
    def __init__(self, c):
        super().__init__(c)
        self.cf = c["cf"]
        size = c["tokens"]
        if c["obs"] in ("O1", "R1", "R2", "H2"):
            from visual import Front

            self.obs = Front(c, ProprioceptionEncoder())
        elif size:
            self.obs = LightweightCNNEncoder(size)
        elif c["obs"] == "state8":
            self.obs = StateEncoder(9, 256)
        else:
            self.obs.__class__ = StateEncoder
        if self.cf:
            self.feedback = nn.Linear(32, 256)
            self.bos = nn.Parameter(torch.zeros(32))
        n = (1 if self.single else 2) + size + 2 + int(self.cf)
        if n != len(self.role):
            self.role = nn.Parameter(
                torch.cat(
                    (self.role.detach(), torch.randn(n - len(self.role), 256) * 0.02)
                )
            )
        mask = torch.zeros(n, n, dtype=torch.bool)
        mask[1:, 0] = True
        mask[2:, 1] = True
        self.block = self.block if self.single else mask
        if c.get("pose", False):
            self.pose_head = nn.Sequential(
                nn.Linear(size * 256, 128), nn.SiLU(), nn.Linear(128, 4)
            )

    def advance(self, h, z, prev, valid, t, pc=None, intervention=""):
        hist = self.act(torch.cat((prev, valid.float()[:, None]), 1))
        if self.training and self.c.get("history_drop", 0):
            hist = hist.masked_fill(
                (
                    (torch.rand(len(t), device=t.device) < self.c["history_drop"])
                    & valid
                )[:, None],
                0.0,
            )
        parts = [h, z, hist[:, None]]
        if self.cf:
            assert pc is not None
            if intervention == "prev_shuffle":
                pc = pc.roll(1, 0)
            if intervention == "prev_constant":
                pc = torch.where(valid, torch.zeros_like(pc), pc)
            e = torch.where((pc < 0)[:, None], self.bos, self.emb(pc.clamp_min(0)))
            if self.c["null"]:
                e = self.bos.expand_as(e)
            f = self.feedback(e)
            if intervention == "prev_zero":
                f = torch.where(valid[:, None], torch.zeros_like(f), f)
            parts.append(f[:, None])
        x = torch.cat(parts, 1) + self.role
        for layer in self.layers:
            x = layer(x, src_mask=self.block if self.c["arch"] == "J" else None)
        new = self.norm(x[:, : h.size(1)])
        if self.c["rate"] > 1:
            new = torch.stack(
                (
                    torch.where((t % self.c["rate"] == 0)[:, None], new[:, 0], h[:, 0]),
                    new[:, 1],
                ),
                1,
            )
        return new, self.contact(new[:, 0]).float()


def encode(net, ds, b):
    import time

    n, t = b["t"].shape
    if net.c["obs"] == "O1":
        inp = (b["obs"][:, :, 2:].flatten(0, 1), b["prop"].flatten(0, 1))
    elif net.c["tokens"]:
        start = time.perf_counter()
        rgb = torch.from_numpy(ds.rgb[b["index"].reshape(-1)]).to(b["t"].device)
        ds.wait += time.perf_counter() - start
        ds.encoded += len(rgb)
        inp = (rgb, b["prop"].flatten(0, 1))
    else:
        inp = (
            b["obs"]
            if net.c["obs"] == "state6"
            else torch.cat((b["obs"], b["prop"][..., 2:]), -1)
        )
        inp = inp.flatten(0, 1)
    b["z"] = net.obs(inp).reshape(n, t, -1, 256)


def unroll(net, b, h, pc):
    hs = []
    ls = []
    pcs = []
    for j in range(b["t"].shape[1]):
        t = b["t"][:, j]
        real = b["real"][:, j]
        pcs.append(pc)
        new, l = net.advance(h, b["z"][:, j], b["prev"][:, j], t > 0, t, pc)
        h = torch.where(real[:, None, None], new, h)
        if net.cf:
            with torch.no_grad():
                sample = (l.detach() - torch.empty_like(l).exponential_().log()).argmax(
                    1
                )
                use = b["me"][:, j]
                if net.c["ss"]:
                    use = use & (torch.rand_like(l[:, 0]) >= net.c["ss"])
                pc = torch.where(real, torch.where(use, b["edge"][:, j], sample), pc)
        hs.append(h)
        ls.append(l)
    b["pc"] = torch.stack(pcs, 1)
    return h, torch.stack(hs, 1), torch.stack(ls, 1), pc.detach()
