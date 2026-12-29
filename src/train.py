from engine import *
import fcntl, shutil, platform


def save(p, obj):
    q = p.with_suffix(".tmp")
    torch.save(obj, q)
    q.replace(p)


def dump(p, o):
    q = p.with_suffix(".tmp")
    q.write_text(json.dumps(o, indent=2))
    q.replace(p)


def evaluate(net, stats, seeds, path, mode="main", trace=False):
    rows = []
    samples = []
    for i in range(8 if net.cond and mode == "main" else 1):
        for j in range(0, len(seeds), 100):
            a, b = run(net, stats, seeds[j : j + 100], offset=i, keep=trace, mode=mode)
            rows += a
            if trace and i == 0:
                samples.append(b)
        print(path, i, summary(rows), flush=True)
    savecsv(path, rows)
    if trace:
        np.savez_compressed(path.with_suffix(".npz"), tracks=np.concatenate(samples))
    return summary(rows) | {
        "old30": (
            summary([x for x in rows if x["scene"] in pools["dev"]])
            if seeds == pools["expanded"]
            else None
        )
    }


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def link(a, b):
    t = b.with_suffix(".partial")
    t.unlink(missing_ok=True)
    os.link(a, t)
    t.replace(b)


def select(p, dev):
    score = max(dev, key=lambda r: r["score"])
    success = max(dev, key=lambda r: r["success"])
    joint = max(
        [r for r in dev if r["score"] >= score["score"] - 0.01],
        key=lambda r: (r["success"], r["score"]),
    )
    for label, r in [("score", score), ("success", success), ("joint", joint)]:
        link(p / "checkpoints" / (r["key"] + ".pt"), p / ("best_" + label + ".pt"))
    dump(p / "selection.json", dict(joint=joint, score=score, success=success))


def main(key, name, d, seed, epochs, obs, source):
    seed = int(seed)
    epochs = int(epochs)
    p = Path("runs", key)
    p.mkdir(exist_ok=True, parents=True)
    lock = open(p / "job.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (p / "DONE").exists():
        return
    cp = p / "checkpoints"
    cp.mkdir(exist_ok=True, parents=True)
    c = config(name, seed, d, epochs, obs)
    assert (
        Path("src/config/freeze.ok").read_text()
        == hashlib.sha256(Path("src/config/frozen.json").read_bytes()).hexdigest()
    )
    assert not c["tokens"] or obs == "O1" or (visionpath(c) / "accepted.json").exists()
    fast = obs == "R2"
    if (p / "config.yaml").exists():
        oldcfg = yaml.safe_load((p / "config.yaml").read_text())
        if fast:
            assert oldcfg["eval"]["every"] in (5, 20)
            oldcfg["eval"]["every"] = 5
        assert oldcfg == c
    if fast:
        c["eval"]["every"] = 20
        print("checkpoint interval 5, dev interval 20", flush=True)
    (p / "config.yaml").write_text(yaml.safe_dump(c))
    (p / "command.txt").write_text(
        "CUDA_VISIBLE_DEVICES="
        + os.getenv("CUDA_VISIBLE_DEVICES")
        + " python -u "
        + " ".join(sys.argv)
    )
    ds, net, opt = setup(c)
    ema = copy.deepcopy(net).requires_grad_(False)
    hashes = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in Path("src").glob("*.py")
    }
    dump(
        p / "metadata.json",
        dict(
            code=hashes,
            commit=None,
            gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            device=torch.cuda.get_device_name(),
            torch=torch.__version__,
            parameters=sum(a.numel() for a in net.parameters()),
            data=c["sha"],
            seed=seed,
            source=source,
        ),
    )
    train = []
    dev = []
    base = p / "last.pt"
    if base.exists():
        ck = load(base)
        train, dev = ck["train"], ck["dev"]
        net.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["cuda"])
        if fast:
            print(
                "restored model, EMA, optimizer and RNG at epoch",
                len(train),
                flush=True,
            )
    for ep in range(len(train) + 1, epochs + 1):
        row = train_epoch(net, ds, opt, ep, ema=ema)
        train.append(row)
        assert math.isfinite(row["loss"])
        savecsv(
            p / "training.csv",
            [
                {k: v for k, v in a.items() if type(v) not in (list, dict)}
                for a in train
            ],
        )
        print("epoch", ep, "seconds", row["seconds"], flush=True)
        if ep % 5 == 0:
            for tag, model in [("raw", net), ("ema", ema)]:
                k = tag + str(ep)
                f = cp / (k + ".pt")
                save(
                    f,
                    dict(
                        config=c,
                        stats=ds.stats,
                        epoch=ep,
                        tag=tag,
                        model=model.state_dict(),
                    ),
                )
                if fast and ep % 20 != 0:
                    continue
                metrics = evaluate(model, ds.stats, pools["expanded"], p / (k + ".csv"))
                old30 = metrics.pop("old30")
                dev.append(
                    dict(
                        key=k,
                        epoch=ep,
                        tag=tag,
                        dev30_score=old30["score"],
                        dev30_success=old30["success"],
                        **metrics,
                    )
                )
                savecsv(p / "development.csv", dev)
                select(p, [r for r in dev if r["epoch"] % 20 == 0] if fast else dev)
        save(
            base,
            dict(
                config=c,
                model=net.state_dict(),
                ema=ema.state_dict(),
                opt=opt.state_dict(),
                train=train,
                dev=dev,
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
            ),
        )
    (p / "DONE").touch()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="S-R",
        choices=["S-R", "S-B0", "S-B", "S-Discrete", "PolicyKD"],
    )
    parser.add_argument("--obs", default="state6", choices=["state6", "R2"])
    parser.add_argument("--dataset", default="D1", choices=["D1"])
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    if args.model in ("S-B", "S-B0", "S-Discrete") and args.obs != "state6":
        parser.error("State ablations require state6")
    if args.model == "PolicyKD" and args.obs != "R2":
        parser.error("PolicyKD requires --obs R2")
    key = f"{args.model}_{args.dataset}_{args.seed}" + (
        "" if args.obs == "state6" else "_" + args.obs
    )
    # The adapters install the corresponding loss and model in this process.
    import train as runner
    if args.model in ("S-B", "S-B0"):
        import ablation
    elif args.model == "S-Discrete":
        import discrete
    elif args.model == "PolicyKD":
        import distill
    runner.main(key, args.model, args.dataset, args.seed, 100, args.obs, "train")
