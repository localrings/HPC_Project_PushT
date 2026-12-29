from pixels import *
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib, os, sys, json, imageio_ffmpeg as ff, fcntl


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as r:
        for b in iter(lambda: r.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def block(i):
    for j in range(i, min(i + 256, len(obs))):
        images[j] = render(obs[j], size)


def make(name, size):
    global obs, images
    dest = Path("data/vision") / (name + "_" + str(size))
    dest.mkdir(exist_ok=True)
    flag = dest / "accepted.json"
    if flag.exists():
        return
    f = Path("data/" + name + ".npz")
    z = np.load(f)
    source = sha(f)
    assert source == json.load(open(f.with_suffix(".json")))["sha"]
    obs = z["observation"]
    ts = z["timestep"]
    ep = z["episode_id"]
    starts = np.flatnonzero(ts == 0)
    assert np.array_equal(starts, np.r_[0, z["episode_ends"][:-1]])
    prop = proprio(obs, ts)
    assert not prop[starts, 2:].any()
    picks = np.random.default_rng(617).choice(len(starts), 36, replace=False)
    mosaic = Image.new("RGB", (6 * size, 6 * size))
    for i, p in enumerate(picks):
        k = starts[p]
        img = render(obs[k], size)
        mosaic.paste(Image.fromarray(img), (size * (i % 6), size * (i // 6)))
        assert (
            img.shape == (size, size, 3)
            and img.dtype == np.uint8
            and len(np.unique(img[:, :, 0])) > 4
        )
    mosaic.save(dest / "pilot.jpg", quality=95)
    print("pilot", name, size, flush=True)
    tmp = dest / "pixels.partial"
    images = np.lib.format.open_memmap(
        tmp, "w+", dtype="uint8", shape=(len(obs), size, size, 3)
    )
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(block, range(0, len(obs), 256)))
    images.flush()
    for p in picks:
        for k in range(starts[p], z["episode_ends"][p]):
            assert (
                ep[k] == p
                and ts[k] == k - starts[p]
                and np.array_equal(images[k], render(obs[k], size))
            )
            if ts[k]:
                assert np.allclose(prop[k, 2:4], (obs[k, :2] - obs[k - 1, :2]) * 10)
    video = ff.write_frames(
        str(dest / "audit.mp4"),
        (size, size),
        fps=10,
        macro_block_size=1,
        output_params=["-threads", "1"],
    )
    video.send(None)
    for p in picks[:3]:
        for k in range(starts[p], z["episode_ends"][p]):
            video.send(images[k].tobytes())
    video.close()
    np.savez(
        dest / "labels.npz",
        proprioception=prop,
        group_id=z["group"],
        **{
            x: z[x]
            for x in [
                "episode_id",
                "timestep",
                "source",
                "split_id",
                "action",
                "edge_class",
                "edge_loss_mask",
                "delta_loss_mask",
            ]
        }
    )
    assert sha(f) == source
    tmp.replace(dest / "rgb.npy")
    info = dict(
        frames=len(obs),
        source=source,
        rgb=sha(dest / "rgb.npy"),
        labels=sha(dest / "labels.npz"),
        renderer=sha("src/pixels.py"),
        resolution=size,
        checked=picks.tolist(),
        protocol="pre-action geometry rendered at 512 then bilinear, 10Hz backward difference",
        split="preserved in source order",
    )
    t = dest / "meta.tmp"
    t.write_text(json.dumps(info))
    t.replace(flag)
    print("accepted", name, info, flush=True)


if __name__ == "__main__":
    Path("data/vision").mkdir(parents=True, exist_ok=True)
    lock = open("data/vision/build.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    size = int(sys.argv[1])
    for name in sys.argv[2:]:
        make(name, size)
