# Matched residual ablation (R01)

These scripts implement the six-arm development comparison on the same frozen graph autoencoder. The hidden-only arm fits the hidden velocity. The remaining arms fit a joint target using the original fused residual, a second copy of the hidden representation with independent noise, original indegree for the residual gate, a projected pre-graph feature residual, or a residual with the linear component predictable from the hidden representation removed. The published H-only checkpoint and the 600-update hidden-only fit are separate comparators.

## Quick checks

From the repository root, install the detector dependencies and NumPy, SciPy, pandas, and scikit-learn. The numerical check needs only NumPy. The second check uses the detector dependencies and runs on CPU.

    python residual_ablation/validate_residual_math.py
    python residual_ablation/check_candidates.py

The CPU candidate check exercises all six constructions, matched noise/time, the exact raw-degree identity control, the paired hidden initialization and twelve frozen-head cases. It uses synthetic tensors.

## Reproduce a graph and training seed

Use the registered graph inputs and checkpoints with the CUDA environment used by the detector. The input directory contains `<graph>.npz`. A checkpoint directory contains its original `receipt.json`, `scores.npz`, `fit/dm_self.pt`, and either the selected autoencoder checkpoint recorded by `ae_record.json` or a matching external AE passed via `--historical-ae`. Where registered geometry is required, `--geometry` points to the directory containing the corresponding graph geometry NPZ. Each output path must be new. For instance:

    python residual_ablation/diagnose_residuals.py books 0 --inputs assets/inputs --checkpoint assets/training/historical/books/s0 --geometry assets/geometry --output work/diagnostics/books_s0
    python residual_ablation/optimize_residuals.py books 0 --inputs assets/inputs --checkpoint assets/training/historical/books/s0 --geometry assets/geometry --output work/candidates/books_s0

The scripts use `detector/`, `study/`, and `followup_study/` from the repository. The diagnostic and training processes capture the hidden and residual tensors during the same setup call. Each training arm verifies the frozen autoencoder and gate. The scoring path keeps the detector's smoothing and polarity rule and compares against a head fixed at the archived anchor. Inference uses seeds 1729 and 2027 at one, twenty, and the released number of Euler steps. The default six arms, 600 updates, and batch size 2,048 correspond to the recorded screening protocol.

**Reddit recovery.** The historical experiment restored its original angular reference from five authenticated archived score/receipt pairs. Given the registered training directory for this graph, first run:

    python residual_ablation/recover_angular_reference.py reddit --manifest detector/bundle_manifest.json --checkpoints assets/training/historical/reddit --output work/reddit_reference

Use `optimize_residuals_recovery.py` for the Reddit training command, with the same per-group arguments and `--frozen-angular-reference work/reddit_reference/reddit_angular_reference.npz`. The utility requires all five original seed folders (0, 1, 2, 3, 42), verifies the row order and replays each score. Historical Cora used its registered geometry file.

## Evaluate the screening grid

The screening population consists of Books, Elliptic, Cora, Reddit, Amazon extension, and Facebook, each with training seeds 0, 1 and 2. Populate `work/diagnostics/<graph>_s<seed>` and `work/candidates/<graph>_s<seed>` for the complete grid. Evaluation reads per-graph `<graph>.npy` labels separately. The training archive places each checkpoint in exactly one tree, `historical/<graph>/s<seed>` or `extension/<graph>/s<seed>`. Match the detector manifest, checkpoint receipts, registered graph/configuration and evaluation labels. The evaluator validates protocols, node population, predictive vectors, archived scores, and checkpoint digests before computing metric summaries.

    python residual_ablation/evaluate_round.py --diagnostics work/diagnostics --candidates work/candidates --labels assets/evaluation_only --archived-training assets/training --manifest detector/bundle_manifest.json --output work/evaluation

Scores and checkpoints for these observed graphs remain external inputs. The original comparison had 18 groups and 108 fits. Its primary endpoint used macro AP under adaptive geometry at the released integration budget, with graph/seed pairing. None of the five candidates met the frozen screening criterion.

## Protocol identities

The original protocol SHA-256 was `898b8d08a9b4f03e5b3c651140deb810d7bdcb5ebe4818189466c4679af8d435`. The distributed projection drops the two local resource/scheduling metadata fields and preserves all experimental fields. Its exact bytes are bound by the adjacent `PROTOCOL_SHA256`. Fresh candidate receipts use that digest. To evaluate historical receipts, supply the matching original protocol, its adjacent original lock and the matching historical graph manifest/configuration. The amendment records the same-pass capture, negative control, and original-geometry repair.

The implementation is derived from optimize_residuals.py, diagnose_residuals.py, the angular recovery utilities and evaluate_round.py of the recorded R01 experiment. The portable evaluator takes the labels and archive locations as explicit arguments and reads per-graph configurations beside the specified detector manifest.
