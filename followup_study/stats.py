from pathlib import Path
import hashlib
import json

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from scipy.integrate import trapezoid

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(y, score):
    if len(np.unique(y)) != 2:
        return dict(auroc=np.nan, ap=np.nan, pr_auc=np.nan)
    precision, recall, _ = precision_recall_curve(y, score)
    return dict(auroc=100 * roc_auc_score(y, score), ap=100 * average_precision_score(y, score),
                pr_auc=100 * trapezoid(precision[::-1], recall[::-1]))


def interval(values, seed=49817):
    vals = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if vals.ndim == 1:
        boot = rng.choice(vals, (10000, len(vals))).mean(axis=1)
    else:
        by_graph = rng.integers(vals.shape[0], size=(10000, vals.shape[0], 1))
        by_seed = rng.integers(vals.shape[1], size=(10000, 1, vals.shape[1]))
        boot = vals[by_graph, by_seed].mean(axis=(1, 2))
    low, high = np.quantile(boot, (.025, .975))
    return dict(mean=float(vals.mean()), sd=float(vals.std(ddof=1)), low=float(low), high=float(high))
