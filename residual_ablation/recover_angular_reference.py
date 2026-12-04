"""Recover an original angular midrank reference from authenticated score archives.

Only the invertible original angular head s=(oriented_rank(raw)+p)/2 is
supported. This is exact archival recovery, not label fitting or calibration.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


SEEDS = (0, 1, 2, 3, 42)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def rank(values):
    return (rankdata(values, method="average") - 1) / (len(values) - 1)


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.float64).view(np.uint8)).hexdigest()


def recover_one(raw, score, anchor):
    if (anchor["reference_type"] != "angular" or anchor["feature_weight"] != 0
            or anchor["model_weight"] != 0.5 or anchor["decision"] not in ("flip", "keep")):
        raise ValueError("Only unshrunk angular heads with equal model/reference weight are invertible here")
    if bool(anchor["flipped"]) != (anchor["decision"] == "flip"):
        raise ValueError("Inconsistent polarity decision")
    if raw.ndim != 1 or score.shape != raw.shape or len(raw) < 2:
        raise ValueError("Expected matched nontrivial one-dimensional score arrays")
    if not np.isfinite(raw).all() or not np.isfinite(score).all():
        raise ValueError("Nonfinite archive")
    oriented = rank(-raw if anchor["flipped"] else raw)
    recovered = 2 * score - oriented
    n = len(raw)
    if recovered.min() < -1e-12 or recovered.max() > 1 + 1e-12:
        raise ValueError("Recovered angular reference is outside [0,1]")
    # A midrank can be an integer or half integer. Undo only roundoff from
    # subtracting the oriented rank, never modify rank ties based on labels.
    grid_coordinates = recovered * (2 * (n - 1))
    nearest = np.rint(grid_coordinates)
    grid_error = float(np.max(np.abs(grid_coordinates - nearest)))
    if grid_error > 1e-8:
        raise ValueError(f"Recovered values do not lie on the original midrank grid: {grid_error}")
    canonical = nearest / (2 * (n - 1))
    if not np.array_equal(rank(canonical), canonical):
        raise ValueError("Recovered grid values do not form a valid midrank vector")
    error = float(np.max(np.abs(0.5 * (oriented + canonical) - score)))
    if error > 1e-10:
        raise ValueError(f"Original angular head did not replay: {error}")
    return canonical, recovered, dict(n=n, reference_min=float(canonical.min()), reference_max=float(canonical.max()),
                                      half_integer_grid_max_abs_error=grid_error,
                                      grid_projection_max_abs=float(np.max(np.abs(canonical-recovered))),
                                      reference_midrank_identity=True, score_replay_max_abs=error)


def verify_registered_sources(metadata, checkpoints):
    for entry in metadata["sources"]:
        folder = checkpoints / f"s{entry['seed']}"
        for name, expected in (("receipt.json", entry["receipt_sha256"]), ("scores.npz", entry["scores_sha256"])):
            if sha(folder / name) != expected:
                raise ValueError(f"Recovery source hash mismatch: {folder / name}")


def load_verified_reference(path, checkpoints, dataset, manifest):
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["status"] != "verified" or metadata["dataset"] != dataset or metadata["labels_read"] is not False:
        raise ValueError("Invalid angular-reference recovery metadata")
    if metadata["seeds"] != list(SEEDS) or sha(path) != metadata["artifact_sha256"]:
        raise ValueError("Recovery artifact or five-seed provenance is inconsistent")
    if sha(manifest) != metadata["release_manifest_sha256"]:
        raise ValueError("The recovery used a different released graph registration")
    registration = json.loads(manifest.read_text(encoding="utf-8"))["graphs"][dataset]
    if registration != metadata["graph_registration"]:
        raise ValueError("Graph population registration changed")
    with np.load(path, allow_pickle=False) as artifact:
        if artifact.files != ["reference"]:
            raise ValueError("Reference archive must contain exactly the reference array")
        reference = artifact["reference"].copy()
    if reference.shape != (registration["nodes"],) or array_sha(reference) != metadata["reference_sha256"]:
        raise ValueError("Reference array identity mismatch")
    if not np.array_equal(rank(reference), reference) or reference.min() < 0 or reference.max() > 1:
        raise ValueError("Invalid reference midrank array")
    verify_registered_sources(metadata, checkpoints)
    # Reproduce all five archival inversions, rather than trusting metadata flags.
    for entry in metadata["sources"]:
        folder = checkpoints / f"s{entry['seed']}"
        receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
        with np.load(folder / "scores.npz", allow_pickle=False) as scores:
            recovered, _, _ = recover_one(scores["raw"], scores["score"], receipt["scoring"]["geometry_diagnostics"])
        if not np.array_equal(reference, recovered):
            raise ValueError("A source seed recovered a different angular reference")
    return reference, metadata, sha(metadata_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--checkpoints", type=Path, required=True, help="Graph folder containing s0/s1/s2/s3/s42")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="NEW directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    registration = json.loads(args.manifest.read_text(encoding="utf-8"))["graphs"][args.dataset]
    canonical, first, sources, raw_cross_seed_max = None, None, [], 0.0
    for seed in SEEDS:
        folder = args.checkpoints / f"s{seed}"
        receipt_path, score_path = folder / "receipt.json", folder / "scores.npz"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (receipt["status"] != "complete" or receipt["labels_read"] is not False
                or receipt["dataset"] != args.dataset or receipt["seed"] != seed):
            raise ValueError("Invalid archived training receipt")
        if sha(score_path) != receipt["scores_sha256"]:
            raise ValueError("Score archive does not match original training receipt")
        with np.load(score_path, allow_pickle=False) as data:
            reference, recovered, diagnostics = recover_one(data["raw"], data["score"], receipt["scoring"]["geometry_diagnostics"])
        if len(reference) != registration["nodes"]:
            raise ValueError("Graph population differs from released registration")
        if canonical is None:
            canonical, first = reference, recovered
        if not np.array_equal(reference, canonical):
            raise ValueError("Recovered reference is not exactly shared across all five seeds")
        raw_cross_seed_max = max(raw_cross_seed_max, float(np.max(np.abs(recovered-first))))
        sources.append(dict(seed=seed, receipt_path=str(receipt_path.resolve()), receipt_sha256=sha(receipt_path),
                            scores_path=str(score_path.resolve()), scores_sha256=sha(score_path),
                            anchor=receipt["scoring"]["geometry_diagnostics"], diagnostics=diagnostics))
    path = args.output / f"{args.dataset}_angular_reference.npz"
    np.savez_compressed(path, reference=canonical)
    metadata = dict(status="verified", created_utc=datetime.now(timezone.utc).isoformat(), dataset=args.dataset,
                    labels_read=False, new_model_fits=0, seeds=list(SEEDS), graph_registration=registration,
                    release_manifest_sha256=sha(args.manifest), recovery_code_sha256=sha(Path(__file__)),
                    formula="p = 2 * archived_score - midrank(-archived_raw) if flipped, otherwise midrank(raw)",
                    scope="Only original unshrunk angular head, feature_weight=0, model_weight=0.5; not magnitude heads",
                    rounding_policy="Verify half-integer midrank grid within 1e-8 grid units, then use its unique nearest grid point",
                    raw_cross_seed_max_abs=raw_cross_seed_max, canonical_cross_seed_bitwise_equal=True,
                    artifact_sha256=sha(path), reference_sha256=array_sha(canonical), sources=sources)
    path.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    load_verified_reference(path, args.checkpoints, args.dataset, args.manifest)
    print(json.dumps(dict(status="verified", output=str(path.resolve()), artifact_sha256=sha(path),
                          raw_cross_seed_max_abs=raw_cross_seed_max, canonical_cross_seed_bitwise_equal=True,
                          maximum_replay_error=max(s["diagnostics"]["score_replay_max_abs"] for s in sources))))


if __name__ == "__main__":
    main()
