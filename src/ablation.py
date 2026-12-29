"""Direct regression with optional edge supervision. Run this adapter in its own process."""
import engine, train as fit, sys
from engine import torch, copy

def config(name, seed=42, d='D1', epochs=100, obs='state6'):
    c = engine.config('S-R', seed, d, epochs, obs)
    assert c['arch'] == 'S' and c['ar'] and (c['K'] == 4) and (d == 'D1')
    c['name'] = name
    if name in ('S-B', 'S-B0'):
        c['loss'].update(strategy='none', edge_weight=0.2 if name == 'S-B' else 0.0)
        c['eval'].update(decode='deterministic', dev_reps=1, test_reps=1)
    else:
        raise ValueError(name)
    return c
fit.config = config
