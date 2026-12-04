"""Score completed unlabeled runs against the release-registered local labels."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata


STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parent / "detector"
sys.path.insert(0, str(ROOT))
from evaluate import metric, verify_sha256


def corr(a, b):
    a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else None


def write_rows(path, rows):
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_group(base, manifest, labels, mode):
    metrics, distributions, ranks, training, gradients, parity = [], [], [], [], [], []
    for directory in sorted(base.glob("*/")):
        meta = json.loads((directory / "record.json").read_text(encoding="utf-8"))
        dataset = meta["dataset"]
        identity = dict(dataset=dataset, seed=meta["seed"])
        registration = manifest["graphs"][dataset]
        assert meta["labels_read"] is False
        assert meta["seed"] in manifest["seeds"]
        path = labels / f"{dataset}.npy"
        verify_sha256(path, registration["labels_sha256"])
        y = np.load(path, allow_pickle=False)
        eligible = y >= 0
        assert len(y) == registration["nodes"] and int(eligible.sum()) == registration["eligible"]
        assert int((y == 1).sum()) == registration["positives"]
        path = directory / "predictions.npz"
        verify_sha256(path, meta["predictions_sha256"])
        head = meta["heads"]
        with np.load(path, allow_pickle=False) as pred:
            for key in pred.files:
                arm, layer = key.split("/")
                scores = pred[key]
                auc, ap = metric(y[eligible], scores[eligible])
                head_info = head.get(arm, {}) if layer == "score" else {}
                metrics.append(dict(**identity, arm=arm, layer=layer, auc=auc, ap=ap,
                                    head_flipped=head_info.get("flipped"),
                                    model_weight=head_info.get("model_weight"),
                                    agreement=head_info.get("agreement"),
                                    branch=head_info.get("reference_type")))
            if mode == "ref":
                published = f'flow{meta["published_steps"]}-1729'
                for layer in ("raw", "score"):
                    parity.append(dict(**identity, layer=layer,
                                       relative_rms=meta[f"published_{layer}_relative_rms"],
                                       spearman=corr(pred[f"archived/{layer}"], pred[f"{published}/{layer}"]),
                                       geometry=meta["geometry"], gpu=meta["gpu"], torch=meta["torch"],
                                       peak_cuda_mib=meta["peak_cuda_mib"]))
                for arm in ("flow1", "flow5", "flow20", "gaussian", "permute"):
                    for layer in ("q", "raw", "score"):
                        anchor = pred[f"{arm}-1729/{layer}"]
                        for other in (2027, 6553, "mean", "ae"):
                            compare = f"{arm}-{other}" if isinstance(other, int) else other
                            ranks.append(dict(**identity, arm=arm, layer=layer, compare=compare,
                                              spearman=corr(anchor, pred[f"{compare}/{layer}"])))
        if mode in ("ref", "moments"):
            for arm, data in meta["distribution"].items():
                if isinstance(data, dict):
                    distributions.append(dict(**identity, arm=arm, **data))
        else:
            for arm, record in meta["arms"].items():
                for t, vals in record["validation"].items():
                    training.append(dict(**identity, arm=arm, t=t, **vals))
                for stats in record["gradient"]:
                    gradients.append(dict(**identity, arm=arm, **stats))
                for variant, data in record["distribution"].items():
                    if isinstance(data, dict):
                        distributions.append(dict(**identity, arm=variant, **data))
                    else:
                        distributions.append(dict(**identity, arm=f"{arm}-{variant}", noise_r_effect=data))
    return dict(metrics=metrics, distributions=distributions, ranks=ranks, training=training,
                gradients=gradients, parity=parity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "bundle_manifest.json").read_text(encoding="utf-8"))
    for mode in ("ref", "diag", "moments"):
        folder = STUDY / "results" / mode
        if not folder.exists():
            continue
        data = evaluate_group(folder, manifest, args.labels, mode)
        for name, rows in data.items():
            if rows:
                write_rows(folder.parent / f"{mode}_{name}.csv", rows)
        print(f"{mode}: {len(data['metrics'])} metric rows", flush=True)


if __name__ == "__main__":
    main()
