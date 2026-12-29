"""Distill a frozen state teacher into the RGB student. Run this adapter in its own process."""
import engine, train as fit, sys, hashlib
from engine import torch, Path, phase
from torch.nn import functional as F

def config(name, seed=42, d='D1', epochs=100, obs='R2'):
    assert name == 'PolicyKD' and obs == 'R2'
    c = engine.config('S-R', seed, d, epochs, obs)
    p = Path('runs', f'S-R_D1_{seed}', 'best_joint.pt')
    c.update(name=name, teacher=str(p), teacher_sha=hashlib.sha256(p.read_bytes()).hexdigest(), kl=0.2, velocity_kd=0.25)
    return c
(base, enc, obj) = (engine.setup, engine.encode, engine.objective)

def setup(c, dev='cuda'):
    global teacher
    (ds, m, opt) = base(c, dev)
    ck = fit.load(c['teacher'])
    assert ck['config']['seed'] == c['seed'] and ck['config']['sha'] == c['sha'] and (ck['stats'] == ds.stats)
    rng = torch.get_rng_state()
    teacher = engine.Policy(ck['config']).eval().requires_grad_(False).to(dev)
    teacher.load_state_dict(ck['model'])
    torch.set_rng_state(rng)
    return (ds, m, opt)

def encode(m, ds, b):
    global state
    enc(m, ds, b)
    with torch.no_grad():
        if (b['t'][:, 0] == 0).all():
            state = teacher.reset(len(b['t']))
        tb = dict(b, z=teacher.obs(b['obs'].flatten(0, 1)).reshape(*b['t'].shape, 1, 256))
        (state, b['th'], b['tl'], _) = engine.unroll(teacher, tb, state, torch.full_like(b['t'][:, 0], -1))

def objective(m, b, h, l):
    (loss, vec) = obj(m, b, h, l)
    ma = b['ma'] & b['real']
    known = b['me'][ma]
    (x, t, z, u, q, e) = [v[ma] for v in (b['prev'], b['t'], h, b['th'], b['tl'], b['edge'])]
    g = phase(t, m.c['flow'])
    p = q.softmax(-1)
    kl = F.kl_div(l[ma].log_softmax(-1), p, reduction='batchmean')

    def known_v(model, hidden):
        return model.velocity(x[known], g[known], hidden[known], model.emb(e[known]))

    def modes(model, hidden):
        return model.modes(x[~known], g[~known], hidden[~known])
    vel = ((known_v(m, z) - known_v(teacher, u)).square().mean(-1).sum() + ((modes(m, z) - modes(teacher, u)).square().mean(-1) * p[~known]).sum()) / len(x)
    terms = [loss, m.c['kl'] * kl, m.c['velocity_kd'] * vel]
    return (sum(terms), vec)
engine.encode = encode
engine.objective = objective
fit.setup = engine.setup = setup
fit.config = config
