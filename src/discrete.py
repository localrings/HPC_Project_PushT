"""Categorical contact and two categorical displacement axes. Run this adapter in its own process."""
import engine, train as fit, evaluate as evaluate6, sys
from engine import torch, nn, phase
from torch.nn import functional as F

def config(name, seed=42, d='D1', epochs=100, obs='state6'):
    assert name == 'S-Discrete'
    c = engine.config('S-R', seed, d, epochs, obs)
    c.update(name=name, bins=513, step_px=0.125, axis_decode='argmax', ar_feedback='detached hard classes')
    c['loss']['strategy'] = 'categorical_marginal'
    return c

class Discrete(engine.Policy):

    def __init__(self, c):
        super().__init__(c)
        self.head[-1] = nn.Linear(256, 1026)
        self.register_buffer('scale', torch.ones(2))

    def classes(self, x, t, h, e):
        return super().velocity(x, t, h, e).reshape(-1, 2, 513)

    def velocity(self, x, t, h, e):
        return (self.classes(x, t, h, e).argmax(-1) - 256) * 2.0 / self.scale

class Data(engine.Episodes):

    def __init__(self, c, dev):
        super().__init__(c, dev)
        b = self.buf
        a = b['prev'][:, 0].clone()
        for i in range(b['t'].size(1)):
            b['prev'][:, i] = a
            a = decode(a, labels(a, b['y'][:, i], self.scale), self)

def labels(a, y, sd):
    return ((y - a) * sd * 8).round().clamp(-256, 256).long() + 256

def decode(a, k, ds):
    return ((ds.mean + ds.scale * a + (k - 256) * 0.125).clamp(0, 512) - ds.mean) / ds.scale

def nll(l, y):
    return -l.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1).sum(-1)

def objective(m, b, h, l):
    ma = b['ma'] & b['real']
    me = b['me'] & b['real']
    ce = F.cross_entropy(l[me], b['edge'][me], reduction='sum')
    (a, y, t, z, e, ok) = [v[ma] for v in (b['prev'], b['y'], b['t'], h, b['edge'], me)]
    g = phase(t, m.c['flow'])
    k = labels(a, y, m.scale)
    v = m.classes(a[ok], g[ok], z[ok], m.emb(e[ok]))
    cost = nll(v, k[ok]).sum()
    u = ~ok
    if u.any():
        v = m.classes(*(w[u].repeat_interleave(8, 0) for w in (a, g, z)), m.emb.weight.repeat(len(a[u]), 1))
        cost = cost - (l[ma][u].log_softmax(-1) - nll(v, k[u].repeat_interleave(8, 0)).view(-1, 8)).logsumexp(-1).sum()
    return (cost / ma.sum().clamp_min(1) + 0.2 * ce / me.sum().clamp_min(1), torch.stack([cost, cost * 0, ce, ma.sum(), me.sum()]).detach())

def ar(m, ds, b, h0, hs, K):
    legal = b['ma'] & b['me'] & b['real']
    if legal.shape[1] < K:
        return
    mask = legal.unfold(1, K, 1).all(-1)
    start = torch.rand_like(mask, dtype=torch.float).masked_fill(~mask, -1).argmax(1)
    ix = mask.any(1).nonzero().flatten()
    if not len(ix):
        return
    j = start[ix]
    h = torch.cat([h0[:, None], hs[:, :-1]], 1)[ix, j].detach()
    a = b['prev'][ix, j]
    cost = 0.0
    for r in range(K):
        i = j + r
        t = b['t'][ix, i]
        (h, _) = m.advance(h, b['z'][ix, i], a, t > 0, t)
        v = m.classes(a, phase(t, m.c['flow']), h, m.emb(b['edge'][ix, i]))
        if r:
            cost = cost + nll(v, labels(a, b['y'][ix, i], ds.scale)).mean()
        a = decode(a, v.argmax(-1), ds)
    return (cost / (K - 1), torch.stack([b['t'][ix, j].long(), b['source'][ix, j].long(), j], 1))
base = engine.setup

def setup(c, dev='cuda'):
    (ds, m, opt) = base(c, dev)
    m.scale.copy_(ds.scale)
    return (ds, m, opt)
engine.Policy = evaluate6.Policy = Discrete
engine.Episodes = Data
engine.objective = objective
engine.ar = ar
fit.setup = engine.setup = setup
fit.config = config
