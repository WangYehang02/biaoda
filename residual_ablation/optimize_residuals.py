"""Label-blind, matched-budget residual candidates on an archived frozen AE.

Historical sources and published model checkpoints are read-only. Each invocation
requires a NEW output directory. Set STUDY_CODE and FOLLOWUP_CODE if the historical
source directories are outside the repository root. DETECTOR_ROOT selects the detector.
"""

import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STUDY = Path(os.environ.get("STUDY_CODE", HERE.parent / "study"))
FOLLOWUP = Path(os.environ.get("FOLLOWUP_CODE", HERE.parent / "followup_study"))
sys.path.insert(0, str(STUDY))
import reference
import residual as historical
from diagnose_residuals import setup_with_capture

_scoring_spec = importlib.util.spec_from_file_location("optimization_fixed_scoring", FOLLOWUP / "scoring.py")
_scoring = importlib.util.module_from_spec(_scoring_spec)
_scoring_spec.loader.exec_module(_scoring)
fixed_head = _scoring.fixed_head

ARMS = ("hidden", "joint_full", "duplicate_h", "raw_degree", "pregraph", "innovation")
PROJECTION_SEED = 60202
INNOVATION_RIDGE = 1e-3
INFERENCE_SEEDS = (1729, 2027)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def array_sha(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().contiguous().numpy()
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def summarize_tensor(x):
    return dict(shape=list(x.shape), sha256=array_sha(x), mean=float(x.double().mean()),
                rms=float(x.double().square().mean().sqrt()),
                clip_fraction=float((x.abs() >= 10).double().mean()))


@torch.no_grad()
def normalize_new_residual(model, values):
    # A width-H block bypasses the cached width-2H original-coordinate statistics.
    normalized, center, scale = model._normalize_clip_with_stats(values)
    if not torch.isfinite(normalized).all() or not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Nonfinite new residual normalization")
    return normalized, dict(mean_sha256=array_sha(center), scale_sha256=array_sha(scale),
                            minimum_scale=float(scale.min()), maximum_scale=float(scale.max()),
                            normalization="actual detector._normalize_clip_with_stats on width H")


@torch.no_grad()
def stable_local(values, edges):
    """Incoming-neighbor deviations, with original h_i empty-neighborhood policy."""
    values = values.double()
    source, destination = edges
    degree = torch.bincount(destination, minlength=len(values)).unsqueeze(1)
    sums = torch.zeros_like(values)
    chunk = max(1, 1_000_000 // values.shape[1])
    for start in range(0, len(source), chunk):
        src, dst = source[start:start + chunk], destination[start:start + chunk]
        sums.index_add_(0, dst, values[dst] - values[src])
    return torch.where(degree > 0, sums / degree.clamp_min(1), values).float()


@torch.no_grad()
def make_targets(runtime, original, h, arms, captured=None):
    width = h.shape[1]
    hidden = original[:, :width]
    model, graph = runtime["model"], runtime["graph"]
    targets, metadata = {}, {}
    if "raw_degree" in arms and (captured is None or not torch.equal(captured["h"], h)):
        raise ValueError("raw_degree requires the SAME setup build's captured residuals and hidden target")
    for arm in arms:
        info = {"node_population": "all input nodes; transductive, no labels", "extra_trainable_parameters": 0}
        if arm in ("hidden", "joint_full"):
            # Hidden keeps the R columns only for identical RNG consumption.
            result = original
            info["construction"] = "archived normalized joint; R input and loss unused for hidden"
        elif arm == "duplicate_h":
            result = torch.cat((hidden, hidden), dim=1)
            info["construction"] = "exact duplicate of standardized H; independently noised blocks"
        elif arm == "raw_degree":
            degree = torch.bincount(graph.edge_index[1], minlength=len(h)).to(h.dtype).unsqueeze(1)
            global_residual, local_residual, augmented_degree = captured["outputs"]
            beta = model.gate_module.bias
            sharpness = model.gate_module.sharpness
            gate = torch.sigmoid((degree - beta) * sharpness)
            identical = torch.equal(degree, augmented_degree)
            if identical:
                # An unchanged degree is an exact negative control. Re-normalizing
                # could otherwise introduce floating-point pseudo-improvements.
                result = original
                normalization = {"normalization": "reuse original joint exactly: degree intervention is identity"}
            else:
                raw = (gate * local_residual + (1 - gate) * global_residual) * model.residual_scale
                residual, normalization = normalize_new_residual(model, raw)
                result = torch.cat((hidden, residual), dim=1)
            info.update(construction="active augmented local residual with ORIGINAL incoming degree in gate",
                        beta=float(beta), sharpness=float(sharpness), residual_scale=float(model.residual_scale),
                        original_degree_sha256=array_sha(degree), augmented_edges_sha256=array_sha(captured["edge"]),
                        mean_local_weight=float(gate.mean()), normalization=normalization,
                        counterfactual_identical=identical)
        elif arm == "pregraph":
            random = np.random.Generator(np.random.PCG64(PROJECTION_SEED))
            # No trainable projection, no label access, same matrix for a given input/output width across seeds.
            matrix = (random.standard_normal((graph.x.shape[1], width)) / math.sqrt(width)).astype(np.float32)
            projected = graph.x @ torch.as_tensor(matrix, device=h.device)
            raw = stable_local(projected, graph.edge_index)
            residual, normalization = normalize_new_residual(model, raw)
            result = torch.cat((hidden, residual), dim=1)
            info.update(construction="(I-P_original) X R, without GCN propagation; empty neighborhood uses XR_i",
                        projection_seed=PROJECTION_SEED, projection_shape=list(matrix.shape),
                        projection_sha256=array_sha(matrix), normalization=normalization)
        elif arm == "innovation":
            x, y = hidden.double(), original[:, width:].double()
            xc, yc = x - x.mean(0), y - y.mean(0)
            gram = xc.T @ xc / len(x)
            ridge = torch.eye(width, dtype=torch.float64, device=h.device) * INNOVATION_RIDGE
            coefficients = torch.linalg.solve(gram + ridge, xc.T @ yc / len(x))
            raw = (yc - xc @ coefficients).float()
            residual, normalization = normalize_new_residual(model, raw)
            result = torch.cat((hidden, residual), dim=1)
            info.update(construction="standardized R minus its centered, label-free ridge prediction from standardized H",
                        ridge=INNOVATION_RIDGE, ridge_objective="mean squared residual + ridge * squared coefficient norm",
                        coefficients_sha256=array_sha(coefficients), normalization=normalization,
                        remaining_energy_fraction=float(raw.double().square().sum() / yc.square().sum().clamp_min(1e-30)))
        else:
            raise ValueError(arm)
        if result.shape != original.shape or not torch.equal(result[:, :width], hidden):
            raise AssertionError("Candidate modified the original hidden target")
        if not torch.isfinite(result).all():
            raise ValueError(f"Nonfinite target for {arm}")
        info.update(target=summarize_tensor(result), hidden_sha256=array_sha(result[:, :width]),
                    residual_sha256=array_sha(result[:, width:]))
        targets[arm], metadata[arm] = result, info
    return targets, metadata


def paired_initialization(runtime, width, seed, device):
    torch.manual_seed(seed)
    parent = runtime["MLPFlowMatching"](2 * width).to(device)
    hidden = runtime["MLPFlowMatching"](width).to(device)
    state = dict(parent.state_dict())
    state["proj_x.weight"] = state["proj_x.weight"][:, :width]
    state["mlp.6.weight"] = state["mlp.6.weight"][:width]
    state["mlp.6.bias"] = state["mlp.6.bias"][:width]
    hidden.load_state_dict(state, strict=True)
    return parent, hidden


def fit_candidate(model, target, arm, width, args, folder):
    historical_arm = "hidden" if arm == "hidden" else "joint_full"
    random = reference.generator(210000 + args.seed, target)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0025)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 100, gamma=0.5)
    count = min(args.batch_size, len(target))
    checkpoints = {0, 50, 200, 400, 600, args.updates}
    trace, gradients = [], []

    def record(step, training=None):
        was_training = model.training
        model.eval()
        validation = historical.validation(model, target, historical_arm, width)
        gradients.extend(historical.gradient_probe(model, target, historical_arm, width, step, count=count))
        event = dict(step=step, validation=validation, training=training, next_learning_rate=optimizer.param_groups[0]["lr"])
        trace.append(event)
        with (folder / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
        model.train(was_training)
        print(f"{args.dataset} seed={args.seed} arm={arm} step={step} H_MSE={validation['uniform']['hidden_mse']:.6g}", flush=True)

    model.train()
    record(0)
    for step in range(1, args.updates + 1):
        values, times, speed = historical.batch_at(target, random, count)
        lh, lr = historical.losses(model, historical_arm, values, times, speed, width)
        loss = lh if lr is None else 0.5 * (lh + lr)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step in checkpoints:
            record(step, dict(hidden_mse=float(lh.detach()), residual_mse=None if lr is None else float(lr.detach()),
                              loss=float(loss.detach()), gradient_norm_before_clip=float(norm)))
    return model.eval(), trace, gradients


class VelocityField(torch.nn.Module):
    def __init__(self, velocity):
        super().__init__()
        self.velocity = velocity

    def forward(self, x, t, **unused):
        return self.velocity(x, t)


@torch.no_grad()
def add_fixed_scores(reader, anchor):
    geometry = reader.runtime["geometry"]
    for key in list(reader.arrays):
        if not key.endswith("/raw"):
            continue
        name = key[:-4]
        score = fixed_head(reader.arrays[key], geometry.reference, geometry.degree_rank, geometry.feature_anchor, anchor)
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite fixed polarity score")
        reader.arrays[name + "/geometry_fixed"] = score


@torch.no_grad()
def score_model(runtime, model, target, width, mean, scale, steps, arm, anchor):
    reader = reference.Readout(runtime)
    distribution = reference.Distribution(target[:, :width])
    stats = {}
    field = VelocityField(model)
    for seed in INFERENCE_SEEDS:
        noise = reference.noise_for(target, seed)
        initial = noise[:, :width].contiguous() if arm in ("hidden", "published") else noise
        for k in sorted({1, int(steps), 20}):
            normalized = reference.sample(runtime, field, initial, k)[:, :width].contiguous()
            name = f"{arm}-k{k}-{seed}"
            reader.add(name, (normalized.double() * scale + mean).float())
            stats[name] = distribution.summary(normalized)
    if anchor is None:
        anchor = reader.heads[f"published-k{steps}-1729"]
    add_fixed_scores(reader, anchor)
    return reader, stats, anchor


def save_scores(folder, reader, stats, anchor):
    path = folder / "predictions.npz"
    np.savez_compressed(path, **reader.arrays)
    result = dict(predictions_sha256=reference.sha256(path), arrays=list(reader.arrays),
                  adaptive_heads=reader.heads, frozen_anchor=anchor, distribution=stats)
    json_write(folder / "scoring.json", result)
    return result


@torch.no_grad()
def archived_scores(args, runtime, node_count):
    """Authenticate the actual historical predictions and its frozen head."""
    receipt_path = args.checkpoint / "receipt.json"
    receipt = reference.read_json(receipt_path)
    path = args.checkpoint / "scores.npz"
    actual = reference.sha256(path)
    if actual != receipt["scores_sha256"]:
        raise ValueError("Archived prediction file SHA-256 disagrees with its receipt")
    anchor = receipt["scoring"]["geometry_diagnostics"]
    geometry = runtime["geometry"]
    with np.load(path, allow_pickle=False) as cached:
        arrays = {layer: np.asarray(cached[layer]).copy() for layer in ("raw", "score")}
    if any(values.shape != (node_count,) or not np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("Invalid archived prediction population")
    replay = fixed_head(arrays["raw"], geometry.reference, geometry.degree_rank, geometry.feature_anchor, anchor)
    parity = float(np.max(np.abs(replay - arrays["score"])))
    if parity > 1e-10:
        raise AssertionError(f"Archived frozen-head self-replay exceeded tolerance: {parity}")
    arrays["geometry_fixed"] = replay
    return arrays, anchor, dict(source_scores_sha256=actual, source_receipt_sha256=reference.sha256(receipt_path),
                               source_scoring=receipt["scoring"], frozen_head_self_replay_max_abs=parity,
                               geometry_source_path=str(args.geometry / f"{args.dataset}.npz") if args.geometry else None,
                               geometry_source_sha256=reference.sha256(args.geometry / f"{args.dataset}.npz")
                               if args.geometry and (args.geometry / f"{args.dataset}.npz").is_file() else None,
                               definition="actual historical archived raw/score, without resampling")


def run(args):
    if args.updates < 1 or args.batch_size < 1:
        raise ValueError("updates and batch-size must be positive")
    # Refuse overwriting even a failed/partial run; retries must use a fresh path.
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state = dict(status="starting", started_utc=utc_now(), dataset=args.dataset, seed=args.seed,
                 labels_read=False, arms_requested=args.arms, protocol_sha256=reference.sha256(args.protocol),
                 source_sha256={str(p.name): reference.sha256(p) for p in
                                (Path(__file__), HERE / "diagnose_residuals.py", STUDY / "reference.py", STUDY / "residual.py", FOLLOWUP / "scoring.py")},
                 updates=args.updates, batch_size=args.batch_size,
                 training_selection="final fixed update, not label or loss selected",
                 baseline_policy="published is a preserved historical baseline; matched hidden has the same NEW optimization budget",
                 hidden_loss_coefficient=1.0, joint_hidden_loss_coefficient=0.5, joint_residual_loss_coefficient=0.5,
                 loss_scaling_limitation="retains historical hidden L_H vs joint (L_H+L_R)/2; gradients not equal-scaled across widths",
                 arms={})
    json_write(args.output / "receipt.json", state)
    try:
        torch.set_float32_matmul_precision("high")
        setup_result, captured, _, implementations = setup_with_capture(args, capture_layers=False)
        runtime, original, h, mean, scale, published, source = setup_result
        width = h.shape[1]
        mean, scale = mean[:, :width], scale[:, :width]
        steps = runtime["cfg"]["inference"]["sample_steps"]
        targets, target_info = make_targets(runtime, original, h, args.arms, captured)
        json_write(args.output / "targets.json", target_info)
        state.update(source=source, published_steps=steps, hidden_width=width,
                     residual_capture="same last _build_z inside prepare_fixed_coordinates; no extra AE encode",
                     residual_implementations=implementations,
                     node_count=len(h), matmul_precision=torch.get_float32_matmul_precision(),
                     shared_training_random_seed=210000 + args.seed, inference_seeds=list(INFERENCE_SEEDS),
                     inference_noise={str(seed): array_sha(reference.noise_for(original, seed)) for seed in INFERENCE_SEEDS})
        base = args.output / "published"
        base.mkdir()
        archived, anchor, archived_info = archived_scores(args, runtime, len(h))
        reader, stats, _ = score_model(runtime, published, original, width, mean, scale, steps, "published", anchor)
        archive_steps = archived_info["source_scoring"]["sampler_steps"]
        archive_seed = archived_info["source_scoring"]["noise_seed"]
        for layer, values in archived.items():
            reader.arrays[f"archived_published-k{archive_steps}-{archive_seed}/{layer}"] = values
        state["archived_published"] = archived_info
        state["published_resampling"] = "frozen published model under paired joint-width noise; not a claim of exact historical score replay"
        state["published"] = save_scores(base, reader, stats, anchor)
        published_key = f"published-k{steps}-1729"
        state["resampled_vs_archived_head"] = dict(
            adaptive_decision=reader.heads[published_key], original_decision=anchor,
            fixed_vs_adaptive_score_max_abs=float(np.max(np.abs(
                reader.arrays[published_key + "/geometry_fixed"] - reader.arrays[published_key + "/score"]))))
        del reader, published
        parent, hidden = paired_initialization(runtime, width, args.seed, h.device)
        from ae_reconstruction import state_sha
        ae_before = state_sha(runtime["model"].ae)
        gate_before = state_sha(runtime["model"].gate_module)
        state.update(initial_joint_sha256=state_sha(parent), initial_hidden_sha256=state_sha(hidden),
                     ae_before_sha256=ae_before, gate_before_sha256=gate_before)
        json_write(args.output / "receipt.json", state)
        for arm in args.arms:
            folder = args.output / arm
            folder.mkdir()
            arm_started = time.monotonic()
            receipt = dict(status="running", arm=arm, labels_read=False, target=target_info[arm],
                           started_utc=utc_now(), initial_state_sha256=state_sha(hidden if arm == "hidden" else parent))
            model = None
            json_write(folder / "receipt.json", receipt)
            try:
                model = copy.deepcopy(hidden if arm == "hidden" else parent)
                model, trace, gradients = fit_candidate(model, targets[arm], arm, width, args, folder)
                weights = folder / "velocity.pt"
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "arm": arm, "width": width, "seed": args.seed, "updates": args.updates}, weights)
                receipt.update(final_state_sha256=state_sha(model), checkpoint_sha256=reference.sha256(weights),
                               validation=trace, gradient_diagnostics=gradients)
                json_write(folder / "receipt.json", receipt)
                reader, stats, _ = score_model(runtime, model, original, width, mean, scale, steps, arm, anchor)
                receipt.update(scoring=save_scores(folder, reader, stats, anchor), status="complete")
                del reader
            except Exception as exc:
                receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                (folder / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"FAILED {args.dataset} s{args.seed} {arm}: {exc}", flush=True)
            finally:
                receipt.update(elapsed_seconds=time.monotonic() - arm_started, finished_utc=utc_now(),
                               peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
                json_write(folder / "receipt.json", receipt)
                state["arms"][arm] = dict(status=receipt["status"], receipt_sha256=reference.sha256(folder / "receipt.json"))
                json_write(args.output / "receipt.json", state)
                del model
                torch.cuda.empty_cache()
        if state_sha(runtime["model"].ae) != ae_before or state_sha(runtime["model"].gate_module) != gate_before:
            raise AssertionError("Frozen autoencoder or gate changed")
        state.update(ae_and_gate_unchanged=True,
                     status="complete" if all(v["status"] == "complete" for v in state["arms"].values()) else "partial_failure")
    except Exception as exc:
        state.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        (args.output / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        state.update(finished_utc=utc_now(), elapsed_seconds=time.monotonic() - started)
        json_write(args.output / "receipt.json", state)
    return 0 if state["status"] == "complete" else 2


def main():
    parser = reference.parser()
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol_round01.json")
    args = parser.parse_args()
    if len(args.arms) != len(set(args.arms)):
        parser.error("Duplicate arms are not allowed")
    if not args.protocol.is_file():
        parser.error("A pre-results protocol file is required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
