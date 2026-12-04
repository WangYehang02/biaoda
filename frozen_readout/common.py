import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_array(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(a.view(np.uint8)).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                          encoding="utf-8")


def protocol():
    file = ROOT / "readout_protocol.json"
    digest = sha(file)
    assert digest == (ROOT / "PROTOCOL_SHA256").read_text(encoding="utf-8").split()[0]
    return read_json(file), digest


def rank01(score):
    assert score.ndim == 1 and len(score) and np.isfinite(score).all()
    return (rankdata(score, method="average") - 1) / max(1, len(score)-1)


def full_noise(shape, seeds):
    return np.stack([np.random.Generator(np.random.PCG64(s)).standard_normal(shape).astype(np.float32)
                     for s in seeds])


def shuffle_indices(mask, seed):
    rng = np.random.default_rng(73351+seed)
    rng.permutation(np.flatnonzero(mask))
    return rng.permutation(np.flatnonzero(~mask))
