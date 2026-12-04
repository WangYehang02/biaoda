"""Append-only recovery runner using an authenticated original angular reference.

The original optimize_residuals.py is imported unchanged. The sole numerical
intervention restores runtime.geometry.reference before any scoring or fit.
"""

import json
from pathlib import Path
import sys

import numpy as np

import optimize_residuals as original
from recover_angular_reference import array_sha, load_verified_reference, sha


def main():
    parser = original.reference.parser()
    parser.add_argument("--arms", nargs="+", choices=original.ARMS, default=list(original.ARMS))
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--protocol", type=Path, default=original.HERE / "protocol_round01.json")
    parser.add_argument("--frozen-angular-reference", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true", help="Authenticate all five original sources on CPU, with no fit")
    args = parser.parse_args()
    if len(args.arms) != len(set(args.arms)) or not args.protocol.is_file():
        parser.error("Unique arms and a protocol file are required")
    reference, metadata, metadata_sha = load_verified_reference(
        args.frozen_angular_reference, args.checkpoint.parent, args.dataset, original.reference.ROOT / "bundle_manifest.json")
    provenance = dict(reference_path=str(args.frozen_angular_reference), reference_file_sha256=sha(args.frozen_angular_reference),
                      metadata_sha256=metadata_sha, reference_sha256=array_sha(reference),
                      recovery_runner_sha256=sha(Path(__file__)), recovery_utility_sha256=sha(Path(__file__).with_name("recover_angular_reference.py")),
                      unchanged_original_runner_sha256=sha(Path(original.__file__)), labels_read=False,
                      all_five_source_receipts_and_scores_reverified=True,
                      source_score_sha256={str(s["seed"]): s["scores_sha256"] for s in metadata["sources"]},
                      scope=metadata["scope"])
    if args.verify_only:
        print(json.dumps(dict(status="verified", new_model_fits=0, provenance=provenance), indent=2))
        return 0
    saved_setup, saved_archived = original.setup_with_capture, original.archived_scores

    def recovered_setup(*setup_args, **kwargs):
        setup_result, captured, layers, implementations = saved_setup(*setup_args, **kwargs)
        runtime, _, h, _, _, _, source = setup_result
        geometry = runtime["geometry"]
        if geometry.diagnostics["reference_type"] != "angular" or len(h) != len(reference):
            raise ValueError("Recovery target is not the registered angular graph population")
        provenance.update(recomputed_reference_sha256=array_sha(geometry.reference),
                          recovered_vs_recomputed_reference_max_abs=float(np.max(np.abs(reference-geometry.reference))))
        geometry.reference = reference.copy()
        source["geometry"] = "original_angular_reference_recovered_from_authenticated_archive"
        source["angular_reference_recovery"] = provenance
        return setup_result, captured, layers, implementations

    def recovered_archive(*archive_args, **kwargs):
        # Runs the ORIGINAL 1e-10 assertion unchanged after the reference restore.
        arrays, anchor, info = saved_archived(*archive_args, **kwargs)
        info.update(geometry_source_path=str(args.frozen_angular_reference),
                    geometry_source_sha256=sha(args.frozen_angular_reference), angular_reference_recovery=provenance)
        return arrays, anchor, info

    original.setup_with_capture, original.archived_scores = recovered_setup, recovered_archive
    try:
        return original.run(args)
    finally:
        original.setup_with_capture, original.archived_scores = saved_setup, saved_archived


if __name__ == "__main__":
    sys.exit(main())
