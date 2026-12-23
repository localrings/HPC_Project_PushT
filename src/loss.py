from core import targets
from network import *
from torch.nn import functional as F


def grid_joint(logits, vg, ug, s):
    err = (vg.float() - ug[:, None]).square().mean(-1)
    return logits.float().log_softmax(-1) - err / (s * s)


def mixture(logits, vg, vf, ug, uf, s, detach=True):
    joint = grid_joint(logits, vg, ug, s)
    resp = joint.softmax(-1)
    if detach:
        resp = resp.detach()
    return (
        -s * s * joint.logsumexp(-1),
        (resp * (vf.float() - uf[:, None]).square().mean(-1)).sum(1),
        resp,
    )


def soft(net, l, edge, me):
    with torch.autocast("cuda", enabled=False):
        return torch.where(
            me[:, None],
            net.emb(edge.masked_fill(~me, 0)),
            (
                l.float().softmax(-1)
                if net.c["softgrad"]
                else l.float().softmax(-1).detach()
            )
            @ net.emb.weight.float(),
        )


def objective(net, b, h, logits, detail=None):
    c = net.c
    f = c["flow"]
    opt = c["loss"]
    ma = b["ma"] & b["real"]
    me = b["me"] & b["real"]
    zero = logits.sum() * 0
    ce = (
        F.cross_entropy(logits[me].float(), b["edge"][me], reduction="sum")
        if opt["edge_weight"]
        else zero
    )
    x, y, t, l, h, edge, ok = [
        v[ma] for v in (b["prev"], b["y"], b["t"], logits, h, b["edge"], me)
    ]
    g, u = phase(t, f), f["H"] * (y - x)
    if opt["alpha"]:
        g, u, xf, tf, uf = targets(x, y, t, f)
    mix = opt["strategy"] == "marginalize"
    idx = ok if mix else slice(None)
    e = None
    if mix:
        e = net.emb(edge[ok])
    elif net.cond:
        e = soft(net, l, edge, ok)
    vg = net.velocity(x[idx], g[idx], h[idx], e)
    lg = (vg - u[idx]).square().sum() * 0.5
    lf = zero
    if opt["alpha"]:
        vf = net.velocity(xf[idx], tf[idx], h[idx], e)
        lf = (vf - uf[idx]).square().sum() * 0.5
    known_lg = lg
    if mix:
        z = ~ok
        modes = net.modes(x[z], g[z], h[z])
        scale = opt["sigma_velocity"]
        if opt["alpha"]:
            a, bf, _ = mixture(
                l[z],
                modes,
                net.modes(xf[z], tf[z], h[z]),
                u[z],
                uf[z],
                scale,
                opt["detach_responsibility"],
            )
            lf = lf + bf.sum()
        else:
            a = -(scale**2) * grid_joint(
                l[z].detach() if c["mixdetach"] else l[z], modes, u[z], scale
            ).logsumexp(-1)
        lg = lg + a.sum()
    if detail is not None:
        with torch.no_grad():
            known = known_lg if mix else (vg[ok] - u[ok]).square().sum() * 0.5
            missing = a.sum() if mix else (vg[~ok] - u[~ok]).square().sum() * 0.5
            hits = (logits[me].argmax(-1) == b["edge"][me]).sum()
            detail.add_(torch.stack([known, missing, ok.sum(), (~ok).sum(), hits]))
    na = ma.sum()
    ne = me.sum()
    loss = ((1 - opt["alpha"]) * lg + opt["alpha"] * lf) / na.clamp_min(1) + opt[
        "edge_weight"
    ] * ce / ne.clamp_min(1)
    return loss, torch.stack([lg, lf, ce, na, ne]).detach()
