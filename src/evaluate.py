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
def latency(m, stats, p):
    dev = "cuda"
    om, sd, am, ad = params(stats)
    env = PushTEnv(legacy=True)
    env.seed(200000)
    raw = env.reset()
    x = features(np.array([raw]))
    h = m.reset(1)
    a = (torch.tensor(x[:, :2], device=dev) - am) / ad
    t = torch.zeros(1, device=dev, dtype=torch.long)
    pc = t - 1
    prop = scaleprop(torch.tensor(np.c_[x[:, :2], np.zeros((1, 3), "f")], device=dev))
    state = torch.tensor(x, device=dev)
    vision = m.c["tokens"] > 0 and m.c["obs"] != "O1"

    def prep(obs, pos):
        if vision:
            return (obs, pos)
        z = (obs - om) / sd
        if m.c["obs"] == "O1":
            return (z[:, 2:], pos)
        return torch.cat((z, pos[:, 2:]), 1) if m.c["obs"] == "state8" else z

    def policy(inp):
        nonlocal h, a, t, pc
        z = m.obs(inp)
        h, l, pc, y = decide(
            m, h, z, a, t, -torch.empty((1, 8), device=dev).exponential_().log(), pc=pc
        )
        action = (am + ad * y).clamp(0, 512)
        a = (action - am) / ad
        t += 1
        return action

    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    resident = (
        torch.tensor(render(x[0], m.c["size"])[None], device=dev) if vision else state
    )
    records = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(1100):
        start = sync()
        image = render(x[0], m.c["size"])[None] if vision else x
        r = time.perf_counter()
        rawgpu = torch.as_tensor(image.copy(), device=dev)
        q = sync()
        pos = scaleprop(
            torch.tensor(np.c_[x[:, :2], np.zeros((1, 3), "f")], device=dev)
        )
        inp = prep(rawgpu, pos)
        out = policy(inp).cpu().numpy()
        end = sync()
        policy(prep(resident, prop))
        res = sync()
        z = m.obs(inp)
        enc = sync()
        hh, l = m.advance(h, z, a, t > 0, t, pc)
        tr = sync()
        e = (l - torch.empty_like(l).exponential_().log()).argmax(-1)
        v = m.velocity(a, phase(t, m.c["flow"]), hh, m.emb(e) if m.cond else None)
        he = sync()
        action = (am + ad * (a + v / 16)).clamp(0, 512).cpu().numpy()
        post = sync()
        env.step(out[0])
        phy = time.perf_counter()
        if i >= 100:
            records.append(
                dict(
                    complete=end - r,
                    resident=res - end,
                    render=r - start,
                    transfer=q - r,
                    encoder=enc - res,
                    transformer=tr - enc,
                    heads=he - tr,
                    postprocess=post - he,
                    physics=phy - post,
                )
            )
    row = dict(
        model=p.name,
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        params=sum(v.numel() for v in m.parameters()),
        peak_MB=torch.cuda.max_memory_allocated() / 2**20,
    )
    for k in records[0]:
        for q, val in zip(
            [50, 95, 99], np.percentile([x[k] * 1000 for x in records], [50, 95, 99])
        ):
            row[("" if k == "complete" else k + "_") + "p" + str(q)] = val
    savecsv(p / "latency.csv", [row])


def main(key, task):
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
    if task == "latency":
        latency(m, stats, p)
    elif task == "test":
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
