"""CPU-only, independently labelled evaluation of frozen round-01 outputs.

No score signs, readouts, checkpoints, or parameters are selected from labels.
Only complete, hash-verified group receipts are evaluated. Output is append-only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


HERE = Path(__file__).resolve().parent
WORK = HERE.parent

LAYERS = ("q", "raw", "score", "geometry_fixed")
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 6020217
PATTERN = re.compile(r"^(?P<arm>[a-z_]+)-k(?P<steps>\d+)-(?P<noise>\d+)/(?P<layer>q|raw|score|geometry_fixed)$")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write(path, obj):
    Path(path).write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def metrics(labels, score, mask=None):
    labels, score = np.asarray(labels), np.asarray(score)
    require(labels.ndim == score.ndim == 1 and labels.shape == score.shape, "Score/label row mismatch")
    require(np.isfinite(score).all(), "Nonfinite scores are not eligible for evaluation")
    selected = (labels >= 0) if mask is None else ((labels >= 0) & np.asarray(mask, bool))
    y, s = labels[selected], score[selected]
    positive = int((y == 1).sum())
    counts = {"n_eligible": int(len(y)), "n_positive": positive, "n_negative": int(len(y) - positive)}
    if positive == 0 or positive == len(y):
        return {**counts, "auroc": None, "ap": None, "metric_status": "insufficient_classes"}
    return {**counts, "auroc": 100.0 * roc_auc_score(y, s), "ap": 100.0 * average_precision_score(y, s), "metric_status": "complete"}


def group_inventory(root, graphs, seeds, kind, cfg, lock, registry, manifest_hash, archive_root, config_root):
    """Verify receipts and all prediction hashes before any evaluation label is read."""
    records, verified = [], []
    for graph in graphs:
        for seed in seeds:
            directory = root / f"{graph}_s{seed}"
            row = {"kind": kind, "dataset": graph, "seed": seed, "directory": str(directory), "status": "missing"}
            receipt_file = directory / "receipt.json"
            try:
                if not receipt_file.is_file():
                    records.append(row)
                    continue
                rec = read(receipt_file)
                row.update(receipt_status=rec.get("status"), receipt_sha256=sha(receipt_file))
                if rec.get("status") != "complete":
                    row.update(status="incomplete_or_failed", reason=rec.get("error", "Receipt is not complete"), arm_statuses=rec.get("arms", {}))
                    records.append(row)
                    continue
                require(rec.get("labels_read") is False, "Label-blind receipt is required")
                require((rec.get("dataset"), rec.get("seed")) == (graph, seed), "Dataset/seed receipt mismatch")
                source = rec if kind == "diagnostics" else rec["source"]
                require(source.get("input_sha256") == registry[graph]["input_sha256"], "Input hash differs from registered graph")
                n = registry[graph]["nodes"]
                if kind == "diagnostics":
                    require(rec.get("bundle_manifest_sha256") == manifest_hash, "Diagnostic bundle registry mismatch")
                    file = directory / "scores.npz"
                    require(sha(file) == rec["scores_sha256"], "Diagnostic scores hash mismatch")
                    with np.load(file, allow_pickle=False) as arrays:
                        require(np.array_equal(arrays["node_id"], np.arange(n)), "Diagnostic node index mismatch")
                        require(arrays["stratum/original_low_degree"].shape == (n,), "Diagnostic low-degree mask shape mismatch")
                        expected = set(rec["score_names"])
                        require(set(arrays.files) == expected, "Diagnostic array name receipt mismatch")
                        for key in arrays.files:
                            require(arrays[key].shape == (n,), f"Diagnostic vector shape mismatch: {key}")
                            require(np.isfinite(arrays[key]).all(), f"Diagnostic nonfinite vector: {key}")
                    row.update(predictions_sha256=rec["scores_sha256"])
                else:
                    require(rec.get("protocol_sha256") == lock, "Candidate protocol hash mismatch")
                    require(rec.get("ae_and_gate_unchanged") is True, "Frozen AE/gate verification missing")
                    require(rec["updates"] == cfg["updates"] and rec["batch_size"] == cfg["batch_size"], "Training budget differs from frozen protocol")
                    require(set(rec["arms_requested"]) == set(cfg["arms"]), "Candidate group must contain all frozen arms")
                    require(rec["inference_seeds"] == cfg["inference_noise_seeds"], "Inference seed mismatch")
                    require(rec["node_count"] == n, "Candidate node count mismatch")
                    steps = int(rec["published_steps"])
                    require(steps == int(read(config_root / f"{graph}.json")["inference"]["sample_steps"]), "Published steps differ from registered configuration")
                    archived = rec["archived_published"]
                    archive_steps = int(archived["source_scoring"]["sampler_steps"])
                    archive_noise = int(archived["source_scoring"]["noise_seed"])
                    require(archive_steps == steps, "Archived and configured published steps differ")
                    source_candidates = [archive_root/cohort/graph/f"s{seed}" for cohort in ("historical", "extension")]
                    source_candidates = [folder for folder in source_candidates if (folder/"receipt.json").is_file()]
                    require(len(source_candidates) == 1, "Exactly one local frozen published source is required")
                    archive_directory = source_candidates[0]
                    require(sha(archive_directory/"scores.npz") == archived["source_scores_sha256"], "Real archived score hash mismatch")
                    require(sha(archive_directory/"receipt.json") == archived["source_receipt_sha256"], "Real archived receipt hash mismatch")
                    for arm in ["published", *cfg["arms"]]:
                        folder = directory / arm
                        score = read(folder / "scoring.json")
                        if arm == "published":
                            require(score == rec["published"], "Published score receipt mismatch")
                        else:
                            arm_receipt = read(folder / "receipt.json")
                            require(rec["arms"][arm]["status"] == arm_receipt["status"] == "complete", f"Arm incomplete: {arm}")
                            require(sha(folder / "receipt.json") == rec["arms"][arm]["receipt_sha256"], f"Arm receipt hash mismatch: {arm}")
                            require(arm_receipt["labels_read"] is False, f"Arm label-blind receipt missing: {arm}")
                            require(score == arm_receipt["scoring"], f"Arm scoring metadata mismatch: {arm}")
                            require(sha(folder / "velocity.pt") == arm_receipt["checkpoint_sha256"], f"Arm checkpoint hash mismatch: {arm}")
                        require(sha(folder / "predictions.npz") == score["predictions_sha256"], f"Predictions hash mismatch: {arm}")
                        expected = {f"{arm}-k{k}-{noise}/{layer}" for k in {1, steps, 20}
                                    for noise in cfg["inference_noise_seeds"] for layer in LAYERS}
                        if arm == "published":
                            expected |= {f"archived_published-k{archive_steps}-{archive_noise}/{layer}" for layer in ("raw", "score", "geometry_fixed")}
                        with np.load(folder / "predictions.npz", allow_pickle=False) as arrays:
                            require(set(arrays.files) == expected == set(score["arrays"]), f"Score array grid mismatch: {arm}")
                            for key in expected:
                                require(arrays[key].shape == (n,) and np.isfinite(arrays[key]).all(), f"Invalid score vector: {key}")
                            if arm == "published":
                                with np.load(archive_directory/"scores.npz", allow_pickle=False) as actual_archive:
                                    for layer in ("raw", "score"):
                                        require(np.array_equal(arrays[f"archived_published-k{archive_steps}-{archive_noise}/{layer}"], actual_archive[layer]), "Embedded historical published score is not an exact archived copy")
                    row.update(published_steps=steps)
                row.update(status="verified")
                verified.append((graph, seed, directory, rec))
            except Exception as exc:
                row.update(status="invalid", reason=f"{type(exc).__name__}: {exc}")
            records.append(row)
    return records, verified


def load_labels(directory, graphs, registry):
    result = {}
    for graph in sorted(graphs):
        file = directory / f"{graph}.npy"
        require(sha(file) == registry[graph]["labels_sha256"], f"Registered label hash mismatch: {graph}")
        values = np.load(file, allow_pickle=False)
        require(values.shape == (registry[graph]["nodes"],), f"Label shape mismatch: {graph}")
        require(set(np.unique(values)) <= {-1, 0, 1}, f"Unknown label coding: {graph}")
        result[graph] = values
    return result


def strata(low):
    return [("all", None)] if low is None else [("all", None), ("original_low_degree", low), ("original_nonlow_degree", ~low)]


def evaluate_verified(diagnostics, candidates, labels):
    diagnostic_rows, noise_rows, masks = [], [], {}
    for graph, seed, directory, rec in diagnostics:
        with np.load(directory / "scores.npz", allow_pickle=False) as arrays:
            low = arrays["stratum/original_low_degree"].astype(bool)
            masks[(graph, seed)] = (low, rec["ae_sha256"])
            for key in sorted(arrays.files):
                if not key.startswith(("block/", "layer/")):
                    continue
                for name, mask in strata(low):
                    diagnostic_rows.append({"dataset": graph, "seed": seed, "score_name": key, "stratum": name,
                                            "orientation": "raw_high_is_anomaly", **metrics(labels[graph], arrays[key], mask)})
    for graph, seed, directory, rec in candidates:
        low = None
        if (graph, seed) in masks:
            low, ae_sha = masks[(graph, seed)]
            require(ae_sha == rec["source"]["ae_sha256"], "Diagnostic strata and candidate AE provenance mismatch")
        for arm in ["published", *rec["arms_requested"]]:
            with np.load(directory / arm / "predictions.npz", allow_pickle=False) as arrays:
                for key in sorted(arrays.files):
                    entry = PATTERN.fullmatch(key)
                    require(entry is not None, f"Unknown candidate score key: {key}")
                    values = entry.groupdict()
                    for name, mask in strata(low):
                        arm_name = "published_paired_noise" if values["arm"] == "published" else values["arm"]
                        noise_rows.append({"dataset": graph, "seed": seed, "arm": arm_name, "steps": int(values["steps"]),
                                           "noise": int(values["noise"]), "layer": values["layer"], "stratum": name,
                                           "published_steps": rec["published_steps"], "low_degree_strata_available": low is not None,
                                           "orientation": "unchanged_original_geometry" if values["layer"] in ("score", "geometry_fixed") else "raw_high_is_anomaly",
                                           **metrics(labels[graph], arrays[key], mask)})
    return pd.DataFrame(diagnostic_rows), pd.DataFrame(noise_rows)


def collapse_noise(frame, expected_noise):
    if frame.empty:
        return pd.DataFrame()
    keys = ["dataset", "seed", "arm", "steps", "layer", "stratum", "published_steps"]
    rows = []
    for names, group in frame.groupby(keys, sort=True, dropna=False):
        row = dict(zip(keys, names))
        if row["arm"] == "archived_published":
            require(len(group) == 1, "Archived original score is one observation, not replicated inference noise")
        else:
            require(set(group.noise) == set(expected_noise) and len(group) == len(expected_noise), "Incomplete or duplicate inference noise grid")
        for count in ["n_eligible", "n_positive", "n_negative"]:
            require(group[count].nunique() == 1, "Inference samples use different evaluation populations")
            row[count] = int(group.iloc[0][count])
        row.update(n_noise=len(group), auroc=float(group.auroc.mean()), ap=float(group.ap.mean()),
                   metric_status="complete" if group.metric_status.eq("complete").all() else "insufficient_classes")
        rows.append(row)
    return pd.DataFrame(rows)


def add_readout_roles(frame):
    """Keep physical steps once in per-seed CSV; duplicate only declared diagnostic roles."""
    if frame.empty:
        return pd.DataFrame()
    subsets = []
    for name, mask in [("published_steps", frame.steps.eq(frame.published_steps)), ("k1", frame.steps.eq(1)), ("k20", frame.steps.eq(20))]:
        section = frame.loc[mask].copy()
        section["readout_steps"] = name
        subsets.append(section)
    return pd.concat(subsets, ignore_index=True)


def absolute_metrics(frame, graphs, seeds):
    """Absolute descriptive metrics retain strata and mark unbalanced grids partial."""
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame()
    roles = add_readout_roles(frame)
    keys = ["arm", "readout_steps", "layer", "stratum"]
    by_graph, macro = [], []
    for values, group in roles.groupby(keys, sort=True):
        shared = dict(zip(keys, values))
        expected = {(g, s) for g in graphs for s in seeds}
        actual = set(zip(group.dataset, group.seed))
        complete = expected == actual and group.metric_status.eq("complete").all()
        graph_values = []
        for graph, rows in group.groupby("dataset", sort=True):
            numeric = {metric:float(rows[metric].mean()) if rows[metric].notna().all() else None for metric in ("ap", "auroc")}
            row = {**shared, "dataset":graph, "n_training_seeds":len(rows),
                   "complete_seeds":set(rows.seed)==set(seeds), **numeric}
            by_graph.append(row)
            graph_values.append(numeric)
        macro.append({**shared, "status":"complete" if complete else "partial_or_insufficient_classes",
                      "graphs_observed":len(graph_values), "expected_graphs":len(graphs),
                      "ap":float(np.mean([r["ap"] for r in graph_values])) if all(r["ap"] is not None for r in graph_values) else None,
                      "auroc":float(np.mean([r["auroc"] for r in graph_values])) if all(r["auroc"] is not None for r in graph_values) else None})
    return pd.DataFrame(by_graph), pd.DataFrame(macro)


def paired_effect(frame, candidate, comparator, graphs, seeds):
    """Paired graph-row and shared seed-column bootstrap; inference noise was collapsed."""
    matrix, missing, observed = [], [], []
    lookup = frame.set_index(["arm", "dataset", "seed"])
    require(lookup.index.is_unique, "Duplicate per-seed comparison rows")
    for graph in graphs:
        per_graph = []
        for seed in seeds:
            left, right = (candidate, graph, seed), (comparator, graph, seed)
            if left not in lookup.index or right not in lookup.index:
                missing.append({"dataset": graph, "seed": seed, "reason": "missing_pair"})
                per_graph.append([np.nan, np.nan])
                continue
            a, b = lookup.loc[left], lookup.loc[right]
            if not np.isfinite([a.ap, b.ap, a.auroc, b.auroc]).all():
                missing.append({"dataset": graph, "seed": seed, "reason": "insufficient_classes"})
                per_graph.append([np.nan, np.nan])
                continue
            d = [float(a.ap-b.ap), float(a.auroc-b.auroc)]
            per_graph.append(d)
            observed.append({"dataset": graph, "seed": seed, "ap_pp": d[0], "auroc_pp": d[1]})
        matrix.append(per_graph)
    matrix = np.asarray(matrix, dtype=float)
    complete = not missing
    graph_rows = []
    for i, graph in enumerate(graphs):
        valid = np.isfinite(matrix[i]).all(axis=1)
        graph_rows.append({"dataset": graph, "paired_seeds": int(valid.sum()),
                           "ap_pp": float(matrix[i, valid, 0].mean()) if valid.any() else None,
                           "auroc_pp": float(matrix[i, valid, 1].mean()) if valid.any() else None})
    result = {"candidate": candidate, "comparator": comparator, "complete": complete,
              "expected_pairs": len(graphs)*len(seeds), "observed_pairs": len(observed), "missing_pairs": missing,
              "graphs": graph_rows, "per_seed": observed,
              "ap_pp": None, "auroc_pp": None, "ap_low95_pp": None, "ap_high95_pp": None,
              "auroc_low95_pp": None, "auroc_high95_pp": None, "positive_graphs": None,
              "largest_gain_graph": None, "leave_largest_gain_out_ap_pp": None}
    if not complete:
        return result
    means = matrix.mean(axis=1)
    point = means.mean(axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    graph_rows_sampled = rng.integers(len(graphs), size=(BOOTSTRAPS, len(graphs)))
    seed_columns_sampled = rng.integers(len(seeds), size=(BOOTSTRAPS, len(seeds)))
    draws = matrix[graph_rows_sampled[:, :, None], seed_columns_sampled[:, None, :]].mean(axis=(1, 2))
    low, high = np.quantile(draws, [.025, .975], axis=0)
    best = int(means[:, 0].argmax())
    result.update(ap_pp=float(point[0]), auroc_pp=float(point[1]), ap_low95_pp=float(low[0]), ap_high95_pp=float(high[0]),
                  auroc_low95_pp=float(low[1]), auroc_high95_pp=float(high[1]), positive_graphs=int((means[:, 0] > 0).sum()),
                  largest_gain_graph=graphs[best], leave_largest_gain_out_ap_pp=float(np.delete(means[:, 0], best).mean()) if len(graphs)>1 else None)
    return result


def check_rule(effect, rule):
    complete = effect["complete"]
    checks = {
        "complete_grid": complete,
        "ap_gain": complete and effect["ap_pp"] >= rule["macro_ap_gain_pp"],
        "positive_ap_ci": complete and effect["ap_low95_pp"] > rule["paired_95ci_lower_gt"],
        "auroc_drop_limit": complete and effect["auroc_pp"] >= -rule["maximum_macro_auroc_drop_pp"],
        "positive_graphs": complete and effect["positive_graphs"] >= rule["minimum_positive_graphs"],
        "leave_largest_gain_graph_out": complete and (not rule["leave_largest_gain_graph_out_ap_positive"]
            or (effect["leave_largest_gain_out_ap_pp"] is not None and effect["leave_largest_gain_out_ap_pp"] > 0)),
    }
    return {"passed": all(checks.values()), "checks": checks}


def summarize(per_seed, cfg, graphs, seeds, stage):
    role_frame = add_readout_roles(per_seed)
    scalar_rows, graph_rows, pair_rows, details = [], [], [], []
    if role_frame.empty:
        combinations = [(s, layer) for s in ("published_steps", "k1", "k20") for layer in LAYERS]
    else:
        combinations = sorted({(s, layer) for s, layer in zip(role_frame.readout_steps, role_frame.layer)})
    for step_role, layer in combinations:
        selected = role_frame.loc[(role_frame.readout_steps == step_role) & (role_frame.layer == layer) & (role_frame.stratum == "all")] if not role_frame.empty else pd.DataFrame(columns=["arm", "dataset", "seed", "ap", "auroc"])
        for arm in cfg["arms"]:
            for base in ("hidden", "published_paired_noise", "archived_published", "joint_full"):
                if arm == base:
                    continue
                effect = paired_effect(selected, arm, base, graphs, seeds)
                effect.update(readout_steps=step_role, layer=layer,
                              primary=step_role=="published_steps" and layer=="score")
                details.append(effect)
                scalar_rows.append({k:v for k,v in effect.items() if k not in {"missing_pairs", "graphs", "per_seed"}})
                for record in effect["graphs"]:
                    graph_rows.append({"candidate": arm, "comparator": base, "readout_steps": step_role, "layer": layer, **record})
                for record in effect["per_seed"]:
                    pair_rows.append({"candidate": arm, "comparator": base, "readout_steps": step_role, "layer": layer, **record})
    decisions = []
    for arm in cfg["arms"]:
        if arm == "hidden":
            decisions.append({"arm": arm, "status": "matched_baseline", "advance_to_confirmation": False, "deploy": False})
            continue
        primary = {d["comparator"]:d for d in details if d["candidate"]==arm and d["primary"]}
        matched = check_rule(primary["hidden"], cfg["promotion_rule"])
        published = check_rule(primary["archived_published"], cfg["promotion_rule"])
        complete = primary["hidden"]["complete"] and primary["archived_published"]["complete"]
        decisions.append({"arm": arm, "status": "partial" if not complete else ("matched_gate_pass" if matched["passed"] else "matched_gate_fail"),
                          "matched_hidden_rule": matched, "archived_published_rule_diagnostic": published,
                          "advance_to_confirmation": stage=="screening" and complete and matched["passed"],
                          "deploy": False,
                          "deployment_note": "No automatic deployment from reused development labels. Published baseline must also be met, and screening/confirmation results must be reviewed together under the frozen protocol."})
    return pd.DataFrame(scalar_rows), pd.DataFrame(graph_rows), pd.DataFrame(pair_rows), details, decisions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnostics", type=Path, default=HERE / "diagnostics")
    p.add_argument("--candidates", type=Path, default=HERE / "candidates")
    p.add_argument("--labels", type=Path, required=True, help="Directory of registered evaluation-only label arrays")
    p.add_argument("--protocol", type=Path, default=HERE / "protocol_round01.json")
    p.add_argument("--manifest", type=Path, default=WORK / "detector" / "bundle_manifest.json")
    p.add_argument("--archived-training", type=Path, required=True, help="Root containing historical/ and extension/ checkpoint trees")
    p.add_argument("--stage", choices=("screening", "confirmation", "all"), default="screening")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    require(not args.output.exists(), "Output must be a new directory; historical evaluation is never overwritten")
    cfg, manifest, lock = read(args.protocol), read(args.manifest), sha(args.protocol)
    lock_path = args.protocol.parent / "PROTOCOL_SHA256"
    require(lock_path.is_file() and lock_path.read_text().strip() == lock, "Protocol lock verification failed")
    graphs = cfg["development_graphs"]
    seeds = cfg[{"screening":"screening_seeds", "confirmation":"confirmation_seeds", "all":"seeds"}[args.stage]]
    registry = manifest["graphs"]
    diag_inventory, diagnostics = group_inventory(args.diagnostics, graphs, seeds, "diagnostics", cfg, lock, registry, sha(args.manifest), args.archived_training, args.manifest.parent / "configs")
    cand_inventory, candidates = group_inventory(args.candidates, graphs, seeds, "candidates", cfg, lock, registry, sha(args.manifest), args.archived_training, args.manifest.parent / "configs")
    labels = load_labels(args.labels, {entry[0] for entry in diagnostics+candidates}, registry)
    diagnostic_rows, noise_rows = evaluate_verified(diagnostics, candidates, labels)
    per_seed = collapse_noise(noise_rows, cfg["inference_noise_seeds"])
    graph_metrics, macro_metrics = absolute_metrics(per_seed, graphs, seeds)
    effects, graph_effects, pairs, details, decisions = summarize(per_seed, cfg, graphs, seeds, args.stage)
    expected = len(graphs)*len(seeds)
    candidate_complete = len(candidates)==expected
    diagnostic_complete = len(diagnostics)==expected
    complete = candidate_complete and diagnostic_complete
    if not complete:
        for decision in decisions:
            if decision["arm"] != "hidden":
                decision["status"] = "partial"
            decision["advance_to_confirmation"] = False
            decision["coverage_gate"] = {"candidate_grid_complete":candidate_complete, "diagnostic_grid_complete":diagnostic_complete}
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, frame in [("diagnostic_metrics.csv", diagnostic_rows), ("per_noise_metrics.csv", noise_rows),
                            ("per_seed_metrics.csv", per_seed), ("paired_effects.csv", effects),
                            ("by_graph_metrics.csv", graph_metrics), ("macro_metrics.csv", macro_metrics),
                            ("by_graph_effects.csv", graph_effects), ("paired_seed_differences.csv", pairs)]:
        frame.to_csv(args.output / filename, index=False)
    write(args.output / "inventory.json", {"diagnostics":diag_inventory, "candidates":cand_inventory})
    write(args.output / "paired_effect_details.json", details)
    summary = {"status": "complete" if complete else "partial", "stage":args.stage,
               "created_beijing":datetime.now(timezone(timedelta(hours=8))).isoformat(),
               "protocol_sha256":lock, "evaluator_sha256":sha(__file__), "manifest_sha256":sha(args.manifest),
               "expected_graphs":graphs, "expected_seeds":seeds, "expected_groups":expected,
               "diagnostic_groups_verified":len(diagnostics), "candidate_groups_verified":len(candidates),
               "all_diagnostics_complete":diagnostic_complete, "all_candidates_complete":candidate_complete,
               "labels": {g:{"path":str(args.labels/f"{g}.npy"), "sha256":registry[g]["labels_sha256"]} for g in labels},
               "aggregation":"Calculate each noise sample metric, average within graph/training seed, then equal-weight seeds and graphs. Never pool nodes or count noise as replicates.",
               "bootstrap":{"replicates":BOOTSTRAPS, "seed":BOOTSTRAP_SEED, "sampling":"paired graph rows and shared paired training-seed columns; same draws for all contrasts"},
               "primary":"published step / unchanged adaptive original geometry score / AP", "units":"metrics percent; differences percentage points",
               "baseline_definitions":{"hidden":"matched 600-update H-only training budget",
                   "published_paired_noise":"frozen published model rescored under shared joint-width noise; adaptive decisions may differ from archival",
                   "archived_published":"exact historical archived raw/score, one inference sample per training seed; fixed column independently replayed"},
               "decisions":decisions, "promotion_assessment_complete":complete,
               "limitations":["All graphs are reused development graphs; bootstrap is descriptive development uncertainty, not independent confirmation.",
                               "Seed confirmation tests new training randomness, not independent graph generalization.",
                               "Insufficient-class strata have null metrics; no label-based sign reversal is performed.",
                               "Candidate failures and missing or invalid groups are retained; incomplete grids cannot advance.",
                               "Actual archived published scores, published model resampled with joint-width paired noise, and short-budget matched hidden are separate baselines.",
                               "The archived geometry_fixed column is a verified replay from archived raw scores; the original archive stored only raw and score."]}
    write(args.output / "summary.json", summary)
    print(json.dumps({"status":summary["status"], "groups":len(candidates), "expected":expected,
                      "advance_to_confirmation":[d["arm"] for d in decisions if d["advance_to_confirmation"]], "output":str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
