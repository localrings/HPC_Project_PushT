import subprocess
from release import checkpoint
from train import *
import statistics as st
from env import PushTEnv


def dist(a):
    f = lambda k: st.mean(float(r[k]) for r in a if r.get(k) not in (None, ""))
    failed = [x for x in a if not x["success"]]
    return dict(
        **summary(a),
        N=len(a),
        severe=f("severe"),
        failure_coverage=st.mean(x["max_coverage"] for x in failed) if failed else None,
        jerk=f("jerk")
    )


@torch.inference_mode()
def timing(m, s, short=False):
    """Wall-clock passes for complete control and synchronized components."""
    dev = m.init.device
    vis = bool(m.c['tokens'])
    sfp = m.c['name'] in ('SFP', 'SFP2')
    H = m.c['flow']['H'] if sfp else 16
    (om, od, am, sd) = params(s, dev)

    def exclusive():
        if short:
            return
        gpu = os.environ['CUDA_VISIBLE_DEVICES']
        if not gpu.isdigit():
            raise ValueError("Expose one physical GPU index")
        pids = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
        if set(map(int, pids.split())) != {os.getpid()}:
            raise RuntimeError('GPU no longer exclusive')

    def stamp():
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        return time.perf_counter()
    if not short:
        torch.cuda.reset_peak_memory_stats()
    times = []
    exclusive()
    # Separate passes keep stage synchronization out of control latency.
    for parts in [False, True]:
        new = True
        for i in range(12 if short else 1100):
            if i % 100 == 0:
                exclusive()
            if new:
                env = PushTEnv(legacy=True)
                env.seed(200000 + i % 30)
                r = env.reset()
                last = r[:2].copy()
                h = m.reset(1)
                a = (torch.tensor(r[None, :2], dtype=torch.float, device=dev) - am) / sd
                t = torch.zeros(1, dtype=torch.long, device=dev)
                pc = t - 1
                j = 0
            t0 = stamp()
            x = features(r[None])
            rgb = render(x[0])[None] if vis else None
            if vis or m.c['obs'] == 'state8':
                prop = scaleprop(torch.tensor(np.r_[r[:2], (r[:2] - last) * 10, j > 0][None], dtype=torch.float, device=dev))
            last = r[:2].copy()
            if vis:
                inp = (torch.tensor(rgb, device=dev), prop)
            else:
                inp = (torch.as_tensor(x, device=dev) - om) / od
                if m.c['obs'] == 'state8':
                    inp = torch.cat([inp, prop[:, 2:]], 1)
            t1 = stamp() if parts else 0
            z = m.obs(inp)
            t2 = stamp() if parts else 0
            (h, l) = m.advance(h, z, a, t > 0, t, pc)
            t3 = stamp() if parts else 0
            if m.cond:
                pc = (l - torch.empty_like(l).exponential_().log()).argmax(1)
            tau = t.remainder(8).float() / H if sfp else phase(t, m.c['flow'])
            v = m.velocity(a, tau, h, m.emb(pc) if m.cond else None)
            t4 = stamp() if parts else 0
            u = (am + sd * (a + v / H)).clamp(0, 512)
            a = (u - am) / sd
            t += 1
            action = u.cpu().numpy()[0].astype(float)
            t5 = stamp()
            (r, _, new, _) = env.step(action)
            j += 1
            new = new or j >= 300
            t6 = stamp()
            if i >= (2 if short else 100):
                if parts:
                    times.append(dict(prep=t1 - t0, encoder=t2 - t1, body_and_logits=t3 - t2, sampling_velocity=t4 - t3, output=t5 - t4))
                else:
                    times.append(dict(control=t5 - t0, physics=t6 - t5, loop=t6 - t0))
    exclusive()
    result = []
    for k in ('prep', 'encoder', 'body_and_logits', 'sampling_velocity', 'output', 'control', 'physics', 'loop'):
        v = np.array([x[k] for x in times if k in x]) * 1000
        result.append(dict(
            stage=k, n=len(v), p50=np.median(v),
            p95=np.percentile(v, 95), p99=np.percentile(v, 99),
            params=sum(x.numel() for x in m.parameters()),
            peak_MB=torch.cuda.max_memory_allocated() / 2**20 if not short else None,
        ))
    return result


def benchmark(key):
    from infer_confirmation import policy

    ck = load(checkpoint(key))
    m = policy(ck, "cuda")
    if next(m.parameters()).dtype != torch.float32:
        raise ValueError("Expected FP32 parameters")
    rows = [dict(model=key, **row) for row in timing(m, ck["stats"])]
    dest = Path("runs/benchmarks") / key
    dest.mkdir(parents=True, exist_ok=True)
    savecsv(dest / "latency.csv", rows)
    dump(dest / "device.json", dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        batch=1, warmup=100, samples=1000, dtype="float32", autocast=False,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        checkpoint=hashlib.sha256(checkpoint(key).read_bytes()).hexdigest(),
    ))
    print(dest, next(r for r in rows if r["stage"] == "control"))


def main(key, task):
    if task == "latency":
        return benchmark(key)
    p = Path("runs", key)
    ck = load(p / "best_joint.pt")
    c = ck["config"]
    if c["name"] == "S-Discrete":
        from discrete import Discrete
        m = Discrete(c).cuda().eval()
    else:
        m = Policy(c).cuda().eval()
    m.load_state_dict(ck["model"])
    stats = ck["stats"]
    if task == "test":
        dest = p / "final_rows.csv"
        evaluate(m, stats, pools["final"], dest, trace=True)
        a = list(csv.DictReader(open(dest)))
        for r in a:
            for k in ["success", "steps", "severe"]:
                r[k] = int(r[k])
            for k in ["score", "max_coverage", "final_reward"]:
                r[k] = float(r[k])
        assert len(a) == (1600 if m.cond else 200)
        savecsv(
            p / "metrics.csv",
            [dict(model=key, epoch=ck["epoch"], tag=ck["tag"], **dist(a))],
        )
        dest.replace(p / "test.csv")
    else:
        modes = ["main", "history", "perturb", "reset_d", "swap_d"]
        if not m.single:
            modes += ["reset_m", "swap_m"]
        if m.cond:
            modes += ["argmax", "zero", "mean", "shuffle", "near0", "near1"]
        if m.cf:
            modes += ["prev_zero", "prev_shuffle", "prev_constant"]
        allrows = []
        rows = []
        for mode in modes:
            a, tr = run(m, stats, pools["dev"], mode=mode, keep=True)
            allrows += a
            rows.append(
                dict(
                    model=key,
                    mode=mode,
                    timing=(
                        "pre-update step 16+32k"
                        if mode.startswith(("reset", "swap"))
                        else ""
                    ),
                    **dist(a)
                )
            )
            np.savez_compressed(p / (mode + ".npz"), tracks=tr)
            savecsv(p / "mechanisms.csv", rows)
            print(rows[-1], flush=True)
        savecsv(p / "interventions.csv", allrows)
        from diagnostic import analyze

        analyze(m, p)
        (p / "MECH_DONE").touch()


if __name__ == "__main__":
    assert len(sys.argv) == 3 and sys.argv[2] in ("test", "latency", "mechanism")
    main(*sys.argv[1:])
