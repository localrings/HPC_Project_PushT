"""Resolve released weights and check the exact bytes before deserialization."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

RELEASE = {"S-R_D1_42_v7": Path("models/S-R.pt"),
           "PolicyKD_D1_42_R2": Path("models/Visual-HSP-KD.pt")}


def checkpoint(key):
    if key not in RELEASE:
        return Path("runs") / key / "best_joint.pt"
    path = RELEASE[key]
    if key == "PolicyKD_D1_42_R2":
        digest = "f75f9122c5df877dc3ac5f1d111e0257819e3fecb749bd3bd31ceaa2af94b3ed"
        if not path.exists():
            data = b"".join(Path(f"{path}.part{i}").read_bytes() for i in range(4))
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Visual checkpoint parts failed verification")
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
    else:
        digest = "093d432e49ac6003b752527b19ec4821ad3a6c715380d89cd39ebcefec516c91"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected checkpoint at {path}")
    return path


if __name__ == "__main__":
    for key in RELEASE:
        print(key, checkpoint(key))
