"""Evaluate an FMGAD-H run using the registered graph's eligible labels."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


DEFAULT_MANIFEST = Path(__file__).resolve().with_name('bundle_manifest.json')


def verify_sha256(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch for {path}')


def metric(labels, scores):
    """Return ROC-AUC and AP in percent, using one threshold per distinct score."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape or not len(y) or not np.isfinite(s).all():
        raise ValueError('Expected equal, nonempty vectors and finite scores')
    if not np.isin(y, (0, 1)).all() or not 0 < y.sum() < len(y):
        raise ValueError('Eligible labels must contain both classes')

    order = np.argsort(-s, kind='stable')
    values = s[order]
    ordered_y = y[order].astype(np.int64)
    ends = np.r_[np.flatnonzero(values[1:] != values[:-1]), len(s) - 1]
    tp = np.r_[0, ordered_y.cumsum(dtype=np.int64)[ends]]
    count = np.r_[0, ends + 1]
    fp = count - tp
    tpr, fpr = tp / tp[-1], fp / fp[-1]
    auc = math.fsum(map(float, (tpr[1:] + tpr[:-1]) * np.diff(fpr))) / 2.0
    ap = math.fsum(map(float, np.diff(tpr) * tp[1:] / count[1:]))
    return 100.0 * auc, 100.0 * ap


def evaluate(dataset, seed, labels_path, run, manifest):
    if dataset not in manifest['datasets'] or seed not in manifest['seeds']:
        raise ValueError(f'{dataset} seed {seed} is outside the registered evaluation grid')
    graph = manifest['graphs'][dataset]
    receipt_path = run / 'receipt.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if (receipt.get('status') != 'complete' or receipt.get('candidate') != 'hidden_only_cached_free'
            or (receipt.get('dataset'), receipt.get('seed')) != (dataset, seed)
            or receipt.get('input_sha256') != graph['input_sha256']
            or receipt.get('nodes') != graph['nodes'] or receipt.get('labels_read') is not False):
        raise ValueError(f'Run receipt does not identify the registered H-only run: {receipt_path}')

    score_path = run / 'scores.npz'
    verify_sha256(score_path, receipt['scores_sha256'])
    with np.load(score_path, allow_pickle=False) as vectors:
        scores = vectors['score']
    shape = (graph['nodes'],)
    if scores.shape != shape or not np.isfinite(scores).all():
        raise ValueError(f'Invalid score array in {score_path}')
    score_record = dict(dtype=str(scores.dtype), shape=list(scores.shape),
                        canonical_sha256=hashlib.sha256(scores.tobytes()).hexdigest())
    if receipt.get('array') != score_record:
        raise ValueError(f'Score vector identity does not match {receipt_path}')

    verify_sha256(labels_path, graph['labels_sha256'])
    labels = np.load(labels_path, allow_pickle=False)
    if labels.shape != shape or not np.isin(labels, (-1, 0, 1)).all():
        raise ValueError(f'Expected one label in {{-1, 0, 1}} per node: {labels_path}')
    eligible = labels >= 0
    eligible_count = int(eligible.sum())
    positive_count = int((labels == 1).sum())
    if (eligible_count, positive_count) != (graph['eligible'], graph['positives']):
        raise ValueError(f'Eligible or positive label counts differ for {dataset}')

    auc, ap = metric(labels[eligible], scores[eligible])
    return dict(dataset=dataset, seed=seed, eligible_nodes=eligible_count, positives=positive_count,
                roc_auc_pct=auc, average_precision_pct=ap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', help='Registered graph ID')
    parser.add_argument('seed', type=int, help='Seed used to train the saved run')
    parser.add_argument('--labels', type=Path, required=True, help='Registered labels .npy file')
    parser.add_argument('--run', type=Path, required=True, help='Folder with receipt.json and scores.npz')
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Registered graph manifest')
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
        result = evaluate(args.dataset, args.seed, args.labels, args.run, manifest)
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
