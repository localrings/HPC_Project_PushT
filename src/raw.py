import zarr, numpy as np


def load():
    z = zarr.open_group("data/raw/pusht/pusht_cchi_v7_replay.zarr", mode="r")
    ends = z["meta/episode_ends"][:].astype("i8")
    starts = np.r_[0, ends[:-1]]
    ep = np.repeat(np.arange(len(ends)), ends - starts)
    return z, dict(
        state=z["data/state"][:].astype("f4"),
        action=z["data/action"][:].astype("f4"),
        n_contacts=z["data/n_contacts"][:].reshape(-1).astype("i8"),
        episode_ends=ends,
        episode_id=ep,
        timestep=np.arange(len(ep)) - starts[ep],
    )


def runs(x, ep):
    b = np.flatnonzero(np.r_[True, (np.diff(x) != 0) | (np.diff(ep) != 0), True])
    return zip(b[:-1], b[1:])
