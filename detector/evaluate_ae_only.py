"""Evaluate a completed AE-only candidate against registered labels."""
import argparse
import json
from pathlib import Path

import numpy as np

import evaluate

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("seed", type=int)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "bundle_manifest.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.dataset not in manifest["datasets"] or args.seed not in manifest["seeds"]:
        parser.error("Dataset or seed outside registered release grid")
    graph = manifest["graphs"][args.dataset]
    receipt_path = args.run / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("status") != "complete" or receipt.get("candidate") != "ae_only_geometry_head" or
            (receipt.get("dataset"), receipt.get("seed")) != (args.dataset, args.seed) or
            receipt.get("nodes") != graph["nodes"] or receipt.get("input_sha256") != graph["input_sha256"] or
            receipt.get("labels_read") is not False or receipt.get("new_ae_fits") != 1 or
            receipt.get("new_flow_fits") != 0 or receipt.get("new_conditional_fits") != 0):
        raise ValueError("Run receipt does not identify a registered AE-only candidate")
    score_path = args.run / "scores.npz"
    evaluate.verify_sha256(score_path, receipt["scores_sha256"])
    with np.load(score_path, allow_pickle=False) as pack:
        score = np.asarray(pack["score"])
    if score.shape != (graph["nodes"],) or not np.isfinite(score).all():
        raise ValueError("Invalid AE-only score vector")
    identity = dict(dtype=str(score.dtype), shape=list(score.shape),
                    canonical_sha256=evaluate.hashlib.sha256(score.tobytes()).hexdigest())
    if identity != receipt["array"]:
        raise ValueError("AE-only score vector identity mismatch")
    candidate_path = Path(__file__).with_name("run_ae_only.py")
    evaluate.verify_sha256(candidate_path, receipt["candidate_code_sha256"])
    evaluate.verify_sha256(args.labels, graph["labels_sha256"])
    labels = np.load(args.labels, allow_pickle=False)
    eligible = labels >= 0
    if (labels.shape != score.shape or not np.isin(labels, (-1, 0, 1)).all() or
            (int(eligible.sum()), int((labels == 1).sum())) !=
            (graph["eligible"], graph["positives"])):
        raise ValueError("Registered labels mismatch")
    auc, ap = evaluate.metric(labels[eligible], score[eligible])
    print(json.dumps(dict(dataset=args.dataset, seed=args.seed, candidate="ae_only_geometry_head",
                          roc_auc_pct=auc, average_precision_pct=ap,
                          receipt_sha256=evaluate.hashlib.sha256(receipt_path.read_bytes()).hexdigest()),
                     indent=2))


if __name__ == "__main__":
    main()
