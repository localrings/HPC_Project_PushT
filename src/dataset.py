from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset


class PushT(Dataset):
    """One sample per decision. Only obs, prev_action and optional prev_target_edge are inputs."""

    def __init__(
        self,
        split="train",
        context=16,
        use_prev_target=True,
        online_modes=None,
        root="data/processed",
    ):
        root = Path(root)
        if context < 1:
            raise ValueError("context must be positive")
        self.L = context
        self.stats = json.loads((root / "stats.json").read_text())
        ids = json.loads((root / "splits.json").read_text())[split]
        with np.load(root / "pusht.npz") as f:
            self.data = {
                k: f[k]
                for k in (
                    "observation",
                    "action",
                    "action_delta",
                    "contact_valid",
                    "target_valid",
                    "target_edge",
                    "contact_edge",
                    "timestep",
                    "episode_id",
                    "causal_mode",
                )
            }
        self.index = np.flatnonzero(np.isin(self.data["episode_id"], ids))
        self.use_prev_target = use_prev_target
        # Never shift the hindsight label. Caller may supply a trace of online policy decisions.
        self.modes = (
            self.data["causal_mode"]
            if online_modes is None
            else np.asarray(online_modes)
        )
        if (
            self.modes.shape != self.data["timestep"].shape
            or self.modes.dtype.kind not in "iu"
            or not np.isin(self.modes, range(-1, 9)).all()
        ):
            raise ValueError("Expected one online decision (-1..8) per original frame")

    def _params(self, key, x):
        stats = self.stats[key]
        if isinstance(x, torch.Tensor):
            return [
                torch.as_tensor(stats[k], device=x.device, dtype=x.dtype)
                for k in ("mean", "std")
            ]
        return [np.asarray(stats[k], np.float32) for k in ("mean", "std")]

    def normalize(self, key, x):
        m, s = self._params(key, x)
        return (x - m) / s

    def denormalize(self, key, x):
        m, s = self._params(key, x)
        return x * s + m

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        d = self.data
        end = self.index[i]
        start = end - min(self.L - 1, d["timestep"][end])
        ix = np.arange(start, end + 1)
        has = d["timestep"][ix] > 0
        prev = ix - has.astype(int)

        def pad(x, value=0):
            y = np.full((self.L, *x.shape[1:]), value, x.dtype)
            y[-len(x) :] = x
            return torch.from_numpy(y)

        pa = self.normalize("action", d["action"][prev])
        pa[~has] = 0
        out = dict(
            obs=pad(self.normalize("obs", d["observation"][ix])),
            prev_action=pad(pa),
            prev_action_valid=pad(has),
            padding_mask=torch.arange(self.L) < self.L - len(ix),
        )
        for k in ("action", "action_delta"):
            out[k] = pad(self.normalize(k, d[k][ix]))
        for k in ("contact_edge", "target_edge", "contact_valid", "target_valid"):
            out[k] = pad(d[k][ix], -1 if k.endswith("edge") else False)
        if self.use_prev_target:
            mode = np.where(has, self.modes[prev], -1).astype("i8")
            out["prev_target_edge"] = pad(mode, -1)
            out["prev_target_valid"] = pad(mode >= 0)
        return out
