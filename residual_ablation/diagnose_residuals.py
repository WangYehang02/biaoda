"""Label-blind diagnostics of the *actual* frozen FMGAD residual path.

CLI is exactly study/reference.py's parser. This program never fits a model,
opens labels, changes the scoring polarity, or changes archived source files.
Layer probes use one captured augmented neighborhood; they are representation
diagnostics, not causal estimates of anomaly information lost by the encoder.
"""

from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

PROJECTION_SEED = 271828
MAX_WIDTH = 64
QUANTILES = (0., .01, .1, .25, .5, .75, .9, .99, 1.)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def quantiles(x):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if not len(x):
        return {"n": 0, "mean": None, "quantiles": None}
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite diagnostic values")
    return {"n": len(x), "mean": float(x.mean()),
            "quantiles": dict(zip(map(str, QUANTILES), map(float, np.quantile(x, QUANTILES))))}


def normalize(x, epsilon=1e-8, clip=True):
    """Stable float64 version of per-coordinate sample-standardization."""
    x = np.asarray(x, dtype=np.float64)
    shifted = x - x[:1]
    centered = shifted - shifted.mean(0, keepdims=True)
    std = shifted.std(0, ddof=int(len(x) > 1), keepdims=True)
    result = centered / (std + epsilon)
    return np.clip(result, -10., 10.) if clip else result


def correlation(x, y):
    x, y = np.asarray(x).reshape(-1), np.asarray(y).reshape(-1)
    x, y = x - x.mean(), y - y.mean()
    den = float(np.linalg.norm(x) * np.linalg.norm(y))
    return None if den <= 1e-30 else float(np.dot(x, y) / den)


def compare(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("Comparison requires matched coordinates")
    row_den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    valid = row_den > 1e-30
    row_cos = np.sum(x[valid] * y[valid], axis=1) / row_den[valid]
    a, b = x - x.mean(0), y - y.mean(0)
    dim_den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    dim_valid = dim_den > 1e-30
    dim_corr = np.sum(a[:, dim_valid] * b[:, dim_valid], axis=0) / dim_den[dim_valid]
    return {"max_abs_difference": float(np.max(np.abs(x - y))),
            "relative_frobenius_error": float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30)),
            "flat_pearson": correlation(x, y), "coordinate_pearson": quantiles(dim_corr),
            "row_cosine": quantiles(row_cos), "undefined_row_cosines": int((~valid).sum()),
            "undefined_coordinate_correlations": int((~dim_valid).sum())}


def local_residual(x, edge):
    """Incoming-edge row mean, retaining duplicates and empty-neighbor semantics."""
    from scipy.sparse import csr_matrix
    x = np.asarray(x, dtype=np.float64)
    src, dst = np.asarray(edge)
    degree = np.bincount(dst, minlength=len(x))
    adj = csr_matrix((np.ones(len(dst)), (dst, src)), shape=(len(x), len(x)))
    return x - (adj @ x) / np.maximum(1, degree[:, None]), degree


def summarize_block(x):
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean(0, keepdims=True)
    return {"shape": list(x.shape), "rms": float(np.sqrt(np.mean(x * x))),
            "centered_rms": float(np.sqrt(np.mean(centered * centered))),
            "coordinate_std": quantiles(x.std(0, ddof=int(len(x) > 1))),
            "zero_std_coordinates": int((x.std(0) == 0).sum()),
            "normalized_clip_fraction": float(np.mean(np.abs(normalize(x)) == 10))}


def project(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape[1] <= MAX_WIDTH:
        return x, {"projected": False, "original_width": x.shape[1]}
    matrix = np.random.Generator(np.random.PCG64(PROJECTION_SEED)).normal(
        size=(x.shape[1], MAX_WIDTH)) / np.sqrt(MAX_WIDTH)
    return x @ matrix, {"projected": True, "original_width": x.shape[1],
                        "projected_width": MAX_WIDTH, "seed": PROJECTION_SEED,
                        "projection_sha256": array_hash(matrix)}


def layer_diagnostics(layers, edge, arrays):
    summaries = {}
    for name, values in layers.items():
        if hasattr(values, "detach"):
            values = values.detach().cpu().numpy()
        x, projection = project(values)
        delta, degree = local_residual(x, edge)
        norm_delta = normalize(delta)
        standardized_input_delta, _ = local_residual(normalize(x), edge)
        connected = degree > 0
        centered = x - x.mean(0, keepdims=True)
        denom = np.linalg.norm(centered[connected])
        summaries[name] = {**projection, "representation": summarize_block(x),
                           "local_residual": summarize_block(delta),
                           "connected_local_over_centered_frobenius":
                           None if denom <= 1e-30 else float(np.linalg.norm(delta[connected]) / denom),
                           "interpretation": "Descriptive energy; not a percentage of anomaly information retained."}
        for key, block in (("raw_local_mse", delta),
                           ("normalized_residual_mse", norm_delta),
                           ("standardized_input_local_mse", standardized_input_delta)):
            arrays[f"layer/{name}/{key}"] = np.mean(block * block, axis=1).astype(np.float32)
    return summaries


def callable_record(fn):
    path = inspect.getsourcefile(fn)
    return {"module": getattr(fn, "__module__", None),
            "qualname": getattr(fn, "__qualname__", str(fn)),
            "file": path, "file_sha256": file_hash(path) if path and Path(path).is_file() else None}


def install_capture(runtime, *, capture_layers=True):
    """Observe existing builds without asking the encoder to run again."""
    model, graph, detector = runtime["model"], runtime["graph"], runtime["detector"]
    captured, layers, hooks = {}, {}, []
    original_residual = detector.compute_dual_residuals_with_degree
    original_virtual = detector.add_virtual_knn_edges
    original_build = model._build_z
    had_instance_build = "_build_z" in model.__dict__
    implementations = {"residual": callable_record(original_residual),
                       "virtual_edges": callable_record(original_virtual)}

    def residual(h, edge, *args, **kwargs):
        result = original_residual(h, edge, *args, **kwargs)
        captured.update(h=h.detach(), edge=edge.detach(), outputs=tuple(a.detach() for a in result))
        return result

    def virtual(edge, *args, **kwargs):
        result = original_virtual(edge, *args, **kwargs)
        captured["virtual_called"] = True
        captured["virtual_input_edge"] = edge.detach()
        captured["virtual_output_edge"] = result.detach()
        return result

    def pre_hook(name):
        def hook(_module, inputs):
            # These are module hooks, not PyG propagation hooks; CSR eligibility
            # remains unchanged. The next layer's input includes actual activation.
            layers[name] = inputs[0].detach().clone()
        return hook

    def out_hook(name):
        def hook(_module, _inputs, output):
            layers[name] = output.detach().clone()
        return hook

    if capture_layers:
        for i, layer in enumerate(model.ae.shared_encoder.convs):
            hooks.append(layer.register_forward_pre_hook(pre_hook(f"gcn_{i}_input")))
            hooks.append(layer.register_forward_hook(out_hook(f"gcn_{i}_preactivation")))
    def build(*args, **kwargs):
        result = original_build(*args, **kwargs)
        captured.update(joint=result[0].detach(), h=result[1].detach(), final=result[2].detach(),
                        build_count=captured.get("build_count", 0) + 1)
        if capture_layers:
            layers["encoder_output"] = result[1].detach()
        return result
    detector.compute_dual_residuals_with_degree = residual
    detector.add_virtual_knn_edges = virtual
    model._build_z = build
    def uninstall():
        detector.compute_dual_residuals_with_degree = original_residual
        detector.add_virtual_knn_edges = original_virtual
        if had_instance_build:
            model._build_z = original_build
        else:
            del model._build_z
        for hook in hooks:
            hook.remove()
    return captured, layers, implementations, uninstall


def setup_with_capture(args, *, capture_layers=True):
    """Capture reference.setup's own final _build_z, not a second encoding.

    Re-encoding is unsafe: CUDA scatter noise can change virtual-kNN ties and
    normalized R materially. Intercept construct only after backend installation;
    remove every wrapper before returning. Historical source stays unchanged.
    """
    sys.path.insert(0, os.environ.get("STUDY_CODE", str(Path(__file__).resolve().parents[1] / "study")))
    import reference
    original_construct = reference.release.construct
    observation = {}
    def construct(*args, **kwargs):
        runtime = original_construct(*args, **kwargs)
        cap, layers, impls, remove = install_capture(runtime, capture_layers=capture_layers)
        observation.update(captured=cap, layers=layers, implementations=impls, uninstall=remove)
        return runtime
    reference.release.construct = construct
    try:
        result = reference.setup(args)
    finally:
        reference.release.construct = original_construct
        if "uninstall" in observation:
            observation["uninstall"]()
    captured = observation["captured"]
    if "outputs" not in captured or "joint" not in captured:
        raise RuntimeError("No residual coordinates captured from reference.setup")
    return result, captured, observation["layers"], observation["implementations"]


def capture_actual_build(runtime):
    """Probe utility only: this intentionally performs an additional build."""
    model, graph = runtime["model"], runtime["graph"]
    captured, layers, implementations, uninstall = install_capture(runtime)
    try:
        joint, h, final = model._build_z(graph.x, graph.edge_index)
        normalized, _, _ = model._normalize_clip_with_stats(joint)
    finally:
        uninstall()
    if "outputs" not in captured:
        raise RuntimeError("Actual _build_z did not call the instrumented residual function")
    return captured, layers, joint, normalized, final, implementations


def main():
    study_path = Path(os.environ.get("STUDY_CODE", str(Path(__file__).resolve().parents[1] / "study")))
    sys.path.insert(0, str(study_path))
    import torch
    from reference import ROOT, parser, setup
    import ae_reconstruction

    args = parser().parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output}")
    started = time.monotonic()
    setup_result, captured, layers, impls = setup_with_capture(args)
    runtime, target, h_setup, _, _, field, source = setup_result
    model, graph = runtime["model"], runtime["graph"]
    model.ae.requires_grad_(False)
    model.gate_module.requires_grad_(False)
    field.requires_grad_(False)
    before_ae = ae_reconstruction.state_sha(model.ae)
    before_gate = ae_reconstruction.state_sha(model.gate_module)
    checkpoint_payload = torch.load(args.checkpoint / "fit/dm_self.pt", map_location="cpu", weights_only=True)
    saved_gate = checkpoint_payload.get("gate_state")
    gate_checkpoint = {"present": saved_gate is not None, "matches_runtime": None}
    if saved_gate is not None:
        runtime_gate = model.gate_module.state_dict()
        gate_checkpoint["matches_runtime"] = (set(saved_gate) == set(runtime_gate)
            and all(torch.equal(saved_gate[k].cpu(), runtime_gate[k].cpu()) for k in saved_gate))
        if not gate_checkpoint["matches_runtime"]:
            raise AssertionError("Archived gate differs from reconstructed frozen release gate")
    del checkpoint_payload, saved_gate
    with torch.no_grad():
        joint, final = captured["joint"], captured["final"]
        normalized, _, _ = model._normalize_clip_with_stats(joint)
    torch.cuda.synchronize()
    if not torch.equal(captured["h"], h_setup):
        raise AssertionError("Same-build encoder capture differs from frozen setup")
    if not torch.equal(normalized, target):
        raise AssertionError("Same-build joint normalization differs from frozen setup")
    cpu = lambda a: a.detach().cpu().numpy()
    h = cpu(captured["h"]).astype(np.float64)
    glob, loc, degree = (cpu(x) for x in captured["outputs"])
    edge = cpu(captured["edge"])
    original_edge = cpu(graph.edge_index)
    raw_degree = np.bincount(original_edge[1], minlength=len(h))
    degree = degree.reshape(-1).astype(np.int64)
    beta = float(model.gate_module.bias.detach())
    raw_kappa = float(model.gate_module._raw_sharpness.detach())
    kappa = float(model.gate_module.sharpness.detach())
    gate = 1. / (1. + np.exp(np.clip(-(degree - beta) * kappa, -700, 700)))
    counterfactual_gate = 1. / (1. + np.exp(np.clip(-(raw_degree - beta) * kappa, -700, 700)))
    threshold = getattr(model, "virtual_degree_threshold", None)
    low = raw_degree < (5 if threshold is None else threshold)
    fused = gate[:, None] * loc + (1. - gate[:, None]) * glob
    hf = normalize(h)
    actual = cpu(normalized).astype(np.float64)
    final_np = cpu(final).astype(np.float64)
    arrays = {"node_id": np.arange(len(h), dtype=np.int64), "degree/original": raw_degree,
              "degree/actual_residual": degree, "gate/local_weight": gate.astype(np.float32),
              "gate/raw_degree_local_weight": counterfactual_gate.astype(np.float32),
              "stratum/original_low_degree": low, "stratum/original_isolated": raw_degree == 0}
    diagnostics = {}
    for name, values in (("global", glob), ("local", loc), ("fused", fused)):
        nf = normalize(values)
        diagnostics[name] = {"raw_summary": summarize_block(values), "raw_vs_H": compare(values, h),
                             "normalized_vs_H": compare(nf, hf),
                             "positive_scale": {str(s): compare(normalize(s * values), nf)
                                                for s in (.1, 1., 10.)}}
        arrays[f"block/{name}/raw_mse"] = np.mean(values * values, axis=1).astype(np.float32)
        arrays[f"block/{name}/normalized_mse"] = np.mean(nf * nf, axis=1).astype(np.float32)
        arrays[f"block/{name}/innovation_from_H_mse"] = np.mean((nf - hf)**2, axis=1).astype(np.float32)
    arrays["block/H/normalized_mse"] = np.mean(hf * hf, axis=1).astype(np.float32)
    layer_stats = layer_diagnostics(layers, edge, arrays)
    gate_stats = {}
    for name, mask in (("all", np.ones(len(h), dtype=bool)), ("original_low_degree", low),
                       ("original_isolated", raw_degree == 0), ("original_nonlow_degree", ~low)):
        gate_stats[name] = {"original_degree": quantiles(raw_degree[mask]),
                            "residual_degree": quantiles(degree[mask]),
                            "actual_global_weight": quantiles((1. - gate)[mask]),
                            "raw_degree_counterfactual_global_weight": quantiles((1. - counterfactual_gate)[mask])}
    invariant = compare(normalize(h - h.mean(0)), hf)
    after_ae = ae_reconstruction.state_sha(model.ae)
    after_gate = ae_reconstruction.state_sha(model.gate_module)
    if (before_ae, before_gate) != (after_ae, after_gate):
        raise AssertionError("Frozen state changed during diagnostics")
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "scores.npz", **arrays)
    report = {**source, "status": "complete", "experiment": "residual_mechanism_diagnostics_v1",
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "labels_read": False, "new_ae_fits": 0, "new_flow_fits": 0,
              "capture": {"strategy": "observe reference.setup final build; never re-encode",
                          "observed_build_count": captured["build_count"],
                          "hidden_bitwise_equal_setup": True, "normalized_joint_bitwise_equal_setup": True,
                          "additional_encoder_calls": 0},
              "gate": {"beta": beta, "raw_sharpness": raw_kappa, "effective_kappa": kappa,
                       "requires_grad": {k: p.requires_grad for k, p in model.gate_module.named_parameters()},
                       "current_release_corrected_flow": model.corrected_flow,
                       "gate_state_sha256": before_gate,
                       "checkpoint_gate": gate_checkpoint,
                       "scope": "Current release gate. This does not assert the legacy joint gate was untrained.",
                       "strata": gate_stats},
              "neighborhood": {"implementation": impls, "virtual_called": captured.get("virtual_called", False),
                               "original_edge_entries": original_edge.shape[1], "actual_edge_entries": edge.shape[1],
                               "original_edge_sha256": array_hash(original_edge), "actual_edge_sha256": array_hash(edge),
                               "virtual_degree_threshold": threshold,
                               "original_low_nodes": int(low.sum()),
                               "low_nodes_still_below_threshold": None if threshold is None else int((low & (degree < threshold)).sum()),
                               "same_edges": bool(np.array_equal(edge, original_edge))},
              "normalization": {"definition": "float64 sample std + 1e-8; clip [-10,10]",
                                "exact_global_identity": invariant,
                                "actual_H_vs_diagnostic": compare(actual[:, :h.shape[1]], hf),
                                "actual_R_vs_diagnostic": compare(actual[:, h.shape[1]:], normalize(final_np)),
                                "configured_residual_scale": model.residual_scale,
                                "raw_fused_vs_actual_scaled": compare(fused * model.residual_scale, final_np)},
              "blocks": diagnostics, "layers": layer_stats,
              "limitations": ["No anomaly labels read; layer energies cannot establish anomaly-signal loss.",
                              "Neighbor means retain original directed multiplicity and empty-neighborhood semantics.",
                              "Layer scores share the final H-derived virtual neighborhood; this is fixed-operator probing.",
                              "Raw amplitude contraction may be undone by standardization; neither is information recovery.",
                              "A duplicated target with independent noise can improve interpolation MSE without new anomaly information.",
                              "Graph decoder, smoothing and original polarity decisions are not changed here."],
              "code_sha256": file_hash(__file__), "reference_code_sha256": file_hash(study_path / "reference.py"),
              "bundle_manifest_sha256": file_hash(ROOT / "bundle_manifest.json"),
              "scores_sha256": file_hash(args.output / "scores.npz"),
              "elapsed_seconds": time.monotonic() - started,
              "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20,
              "score_names": list(arrays)}
    (args.output / "receipt.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": args.dataset, "seed": args.seed, "status": "complete",
                      "beta": beta, "kappa": kappa, "seconds": report["elapsed_seconds"],
                      "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
