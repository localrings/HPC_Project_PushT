"""Frozen State6 confirmation. One atomic file per synchronized pool."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import roll
from infer_confirmation import manifest, policy, load

MODES = ('sampling', 'shuffle', 'uniform', 'average', 'argmax')
DETERMINISTIC = ('average', 'argmax')
RUNS = {42: ('S-R_D1_42_v7', 'ema85'), 43: ('S-R_D1_43', 'ema70'), 44: ('S-R_D1_44', 'ema95')}
ROOT = Path('runs/decoding_ablation')


def donors(active, rng):
    if len(active) < 2:
        raise ValueError("Need at least two donor trajectories")
    while True:
        p = rng.permutation(active)
        if np.all(p != active):
            return p


def velocities(net, prev, tau, h):
    edges = torch.arange(8, device=h.device).repeat(len(h))
    return net.velocity(prev.repeat_interleave(8, 0), tau.repeat_interleave(8),
                        h.repeat_interleave(8, 0), net.emb(edges)).reshape(-1, 8, 2)


def mixture(v, weights):
    return (weights.unsqueeze(-1) * v).sum(1)


class Decoder:
    def __init__(self, mode, seed, scenes, rep, steps, bank=None):
        self.mode = mode
        if mode == 'shuffle':
            if bank is None or bank.shape != (len(scenes), steps):
                raise ValueError("Expected aligned Sampling trajectories")
            self.perm = donors(np.arange(len(scenes)), np.random.default_rng([61001, seed, rep]))
            lengths = (bank >= 0).sum(1)
            valid = np.arange(steps) < lengths[:, None]
            if not lengths.all() or not np.array_equal(valid, bank >= 0) or bank.max() >= 8:
                raise ValueError("Invalid donor sequence")
            # Hold the last observed edge only after the original donor terminated.
            self.replay = bank[self.perm[:, None], np.minimum(
                np.arange(steps), lengths[self.perm, None] - 1)].astype('i8')
        self.uniform = np.stack([np.random.default_rng([61002, seed, s, rep]).integers(
            8, size=steps) for s in scenes])
        self.logs = {k: np.full((len(scenes), steps), -1, dtype='i2')
                     for k in ('proposed', 'used', 'perm')}

    def __call__(self, net, h, o, prev, t, gum, pc, i, alive):
        a = np.flatnonzero(alive)
        if self.mode in ('sampling', 'argmax'):
            rule = 'main' if self.mode == 'sampling' else 'argmax'
            out = roll.decide(net, h, o, prev, t, gum, mode=rule, pc=pc)
            logits, edges = out[1:3]
            # Diagnostic Sampling draw on this branch's state, never fed to Argmax.
            proposed = edges if rule == 'main' else (logits + gum).argmax(-1)
            self.logs['proposed'][a, i] = proposed.cpu().numpy()[a]
            self.logs['used'][a, i] = edges.cpu().numpy()[a]
            return out
        h, l = net.advance(h, o, prev, t > 0, t, pc, 'main')
        e = (l + gum).argmax(-1)
        proposed = e.cpu().numpy()
        self.logs['proposed'][a, i] = proposed[a]
        tau = t.remainder(16).float() / 16 if net.c['flow']['phase'] else t.float() * 0
        if self.mode == 'average':
            # Gumbel draws above are diagnostic only. No feedback edge in S-R.
            v = mixture(velocities(net, prev, tau, h), l.softmax(-1))
            e = torch.full_like(t, -1)
        else:
            if self.mode == 'shuffle':
                self.logs['perm'][a, i] = self.perm[a]
                used = self.replay[:, i]
            else:
                used = self.uniform[:, i]
                assert np.all((used >= 0) & (used < 8))
            self.logs['used'][a, i] = used[a]
            e = torch.as_tensor(used, device=t.device)
            v = net.velocity(prev, tau, h, net.emb(e))
        return h, l, e, prev + v / 16


@torch.inference_mode()
def smoke(net, stats, scenes):
    def compare(a, b):
        np.testing.assert_array_equal(a[:, :, [*range(9), 11]], b[:, :, [*range(9), 11]])
        np.testing.assert_allclose(a[:, :, 9:11], b[:, :, 9:11], atol=1e-14, rtol=0)

    scenes = scenes[:6]
    ref = roll.run(net, stats, scenes, limit=30)[1]
    bank = None
    for mode in MODES:
        dec = Decoder(mode, 42, scenes, 0, 30, bank)
        tr = roll.run(net, stats, scenes, limit=30, decoder=dec)[1]
        if mode == 'sampling':
            compare(ref, tr)
            bank = dec.logs['used'].copy()
            bank[:, 5:] = -1  # Force early ends to exercise hold-last.
        if mode == 'shuffle':
            dec_shuffle_perm = dec.perm
            for j, p in enumerate(dec.perm):
                assert j != p
                n = np.count_nonzero(dec.logs['used'][j] >= 0)
                np.testing.assert_array_equal(dec.logs['used'][j, :n], bank[p, np.minimum(np.arange(n), 4)])
        if mode == 'argmax':
            compare(tr, roll.run(net, stats, scenes, mode='argmax', limit=30)[1])
            valid = dec.logs['used'] >= 0
            np.testing.assert_array_equal(dec.logs['used'][valid], tr[:, :, 7][valid])
        if mode in DETERMINISTIC:
            other = Decoder(mode, 42, scenes, 1, 30)
            compare(tr, roll.run(net, stats, scenes, limit=30,
                                                      offset=1, decoder=other)[1])
        print(mode, 'OK')
    h = net.reset(8)
    x = torch.randn(8, 2, device=h.device)
    t = torch.arange(8, device=h.device)
    tau = t.float()/16
    torch.testing.assert_close(mixture(velocities(net, x, tau, h), torch.eye(8, device=h.device)),
                               net.velocity(x, tau, h, net.emb(t)), atol=1e-5, rtol=1e-5)
    assert np.array_equal(np.sort(dec_shuffle_perm), np.arange(len(scenes)))
    print('one-hot and donors OK')


def check(saved, expected):
    # The first three arms started before the change to donor replay.
    initial = '750f92067bec7a4177bc3e9349a7ea131916bc733d048a52735375d065dfec13'
    # Adding native Argmax leaves the four published decoders unchanged.
    v1 = 'eceb76cb49a1df26e50e08d1e1bf7e294ee4c22a0d779e8b68c7a85ddcd91631'
    old = saved['sources']['decoding.py']
    if ((old == initial and saved['mode'] in ('sampling', 'uniform', 'average'))
            or (old == v1 and saved['mode'] in ('sampling', 'shuffle', 'uniform', 'average'))):
        saved['sources']['decoding.py'] = expected['sources']['decoding.py']
    if saved != expected:
        raise ValueError('Incompatible pool metadata')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=RUNS, default=42)
    parser.add_argument('--edge-mode', choices=MODES, default='sampling')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--rep', type=int, choices=range(8))
    args = parser.parse_args()
    seed, mode = args.seed, args.edge_mode
    run, tag = RUNS[seed]
    scenes, digest = manifest(run)
    path = args.checkpoint or Path('frozen_runs', run, 'checkpoints', tag+'.pt')
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Checkpoint mismatch')
    torch.manual_seed(61003)
    ck = load(path)
    net = policy(ck, args.device)
    if net.cf or not net.cond or net.c['tokens'] or net.c['obs'] == 'state8':
        raise ValueError('Expected frozen State6 HSP without edge feedback')
    if args.smoke:
        return smoke(net, ck['stats'], scenes)
    folder = ROOT / str(seed) / mode
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(seed=seed, mode=mode, run=run, tag=tag, sha256=digest, scenes=scenes,
                batch=200, limit=300, torch=torch.__version__, numpy=np.__version__,
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(Path('src').glob('*.py'))})
    reps = range(1 if mode in DETERMINISTIC else 8)
    if args.rep is not None:
        if args.rep not in reps:
            parser.error(f'{mode} only has rep 0')
        reps = [args.rep]
    for rep in reps:
        bank = None
        if mode == 'shuffle':
            source = folder.parent / 'sampling' / f'{rep}.npz'
            with np.load(source) as data:
                check(json.loads(str(data['meta'])), {**{k:v for k,v in meta.items() if k != 'donor_sha256'}, 'mode':'sampling'})
                assert all(r['rep'] == rep and r['scene'] == scene
                           for r, scene in zip(json.loads(str(data['rows'])), scenes, strict=True))
                bank = data['used']
            meta['donor_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        file = folder / f'{rep}.npz'
        if file.exists():
            with np.load(file) as data:
                check(json.loads(str(data['meta'])), meta)
            continue
        dec = Decoder(mode, seed, scenes, rep, 300, bank)
        rows, tr = roll.run(net, ck['stats'], scenes, offset=rep, decoder=dec)
        assert len(rows) == 200 and np.isfinite(tr).all()
        tmp = file.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(tmp, meta=json.dumps(meta), command=json.dumps(sys.argv),
                            rows=json.dumps(rows), actions=tr[:, :, 5:7],
                            coverage=tr[:, :, 10], **dec.logs)
        os.link(tmp, file)
        tmp.unlink()
        print(seed, mode, rep, sum(r['success'] for r in rows), flush=True)


if __name__ == '__main__':
    main()
