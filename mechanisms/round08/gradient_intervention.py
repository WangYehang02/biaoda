"""R08 gradient-only intervention. No RNG draws, optimizer, clipping, or data I/O.

The caller supplies the original forward_blocks function and already-paired
float32 batches. All arms compute the same three backward passes and all three
candidate gradients before assign_gradients selects the intervention.
"""

import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


ARMS = ("duplicate_joint_control", "duplicate_endpoint_projected_aux",
        "duplicate_aux_norm_matched_shrink")
SHARED_PARAMETER_NAMES = (
    "time_embed.0.weight", "time_embed.0.bias", "time_embed.2.weight", "time_embed.2.bias",
    "proj_x.weight", "proj_x.bias", "mlp.0.weight", "mlp.0.bias",
    "mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias")
HEAD_PARAMETER_NAMES = ("mlp.6.weight", "mlp.6.bias")
POLICY_PATH = Path(__file__).with_name("numerical_policy.json")


def load_policy(path=None):
    with open(POLICY_PATH if path is None else path, encoding="utf-8") as handle:
        policy = json.load(handle)
    if policy["schema_version"] != 1:
        raise ValueError("Unknown numerical policy")
    return policy


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(tensor, name):
    _require(bool(torch.isfinite(tensor).all()), name + " contains nonfinite values")


def _flat64(values):
    return torch.cat([value.detach().reshape(-1).to(torch.float64) for value in values])


def _unflatten(flat, templates):
    result, start = [], 0
    for template in templates:
        size = template.numel()
        result.append(flat[start:start + size].reshape(template.shape).to(template.dtype).clone())
        start += size
    _require(start == flat.numel(), "Incorrect vector partition")
    return tuple(result)


def _norm64(flat):
    return float(torch.sqrt(torch.sum(flat * flat)))


def _cosine(dot, norm_a, norm_b):
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def _tolerances(count, rnorm, pnorm, mnorm, unorm, policy):
    # 2*n*u is a conservative upper bound for gamma_n when n*u < 1/2.
    ku = (count + policy["reduction_operation_padding"]) * (2.0 ** -53)
    _require(ku < .25, "Vector too large for frozen reduction budget")
    gamma = 2.0 * ku
    relative = policy["float32_relative_factor"] * (2.0 ** -24) + policy["float64_reduction_factor"] * gamma
    absolute = policy["absolute_ftz_factor"] * math.sqrt(count) * torch.finfo(torch.float32).tiny
    projection_vector = relative * max(rnorm, pnorm, mnorm) + absolute
    return dict(relative_tolerance=relative, absolute_tolerance=absolute,
                projection_feasibility_tolerance=unorm * projection_vector,
                norm_match_tolerance=relative * max(pnorm, mnorm) + absolute,
                nonexpansion_tolerance=relative * rnorm + absolute,
                s_excess_tolerance=(relative * rnorm + absolute) / rnorm if rnorm else 0.0,
                dot_error_factor=gamma)


@torch.no_grad()
def project_auxiliary(gR, u, *, policy=None):
    """Compute actual float32 P and M; return both and finite Python diagnostics.

    Decisions use the computed float64 dot and norm, without an epsilon or
    clipping s. The numerical policy is a technical acceptance check, not a
    formal interval certificate or a rule that changes any gradient.
    """
    policy = load_policy() if policy is None else policy
    gR, u = tuple(gR), tuple(u)
    _require(len(gR) == len(u) and bool(gR), "Gradient lists differ or are empty")
    for r, direction in zip(gR, u):
        _require(r.shape == direction.shape and r.device == direction.device,
                 "Gradient shape/device mismatch")
        _require(r.dtype == direction.dtype == torch.float32, "Gradients must be float32")
        _finite(r, "gR"); _finite(direction, "u")
    r64, u64 = _flat64(gR), _flat64(u)
    _require(r64.numel() > 0, "Empty gradient vectors")
    dot = float(torch.sum(r64 * u64))
    uu = float(torch.sum(u64 * u64))
    rnorm, unorm = _norm64(r64), math.sqrt(uu)
    active = uu != 0.0 and dot < 0.0
    coefficient = dot / uu if active else 0.0
    if active:
        projected = _unflatten(r64 - coefficient * u64, gR)
        p64 = _flat64(projected)
        pnorm = _norm64(p64)
        s = pnorm / rnorm
        matched = _unflatten(s * r64, gR)
    else:
        projected = tuple(value.clone() for value in gR)
        matched = tuple(value.clone() for value in gR)
        p64, pnorm, s = _flat64(projected), rnorm, 1.0
    for value in projected + matched:
        _finite(value, "Candidate writeback")
    m64 = _flat64(matched)
    mnorm = _norm64(m64)
    dot_p, dot_m = float(torch.sum(u64 * p64)), float(torch.sum(u64 * m64))
    tolerances = _tolerances(r64.numel(), rnorm, pnorm, mnorm, unorm, policy)
    dot_error = tolerances["dot_error_factor"] * float(torch.sum(torch.abs(r64 * u64)))
    norm_difference = abs(mnorm - pnorm)
    diagnostics = dict(
        gradient_numel=r64.numel(), projection_active=active, u_zero=(uu == 0.0), r_zero=(rnorm == 0.0),
        norm_r=rnorm, norm_u=unorm, norm_projected=pnorm, norm_matched=mnorm,
        dot_u_r=dot, dot_u_projected=dot_p, dot_u_matched=dot_m,
        cosine_u_r=_cosine(dot, unorm, rnorm),
        cosine_u_projected=_cosine(dot_p, unorm, pnorm),
        cosine_u_matched=_cosine(dot_m, unorm, mnorm),
        removed_norm=_norm64(r64 - p64), projection_coefficient=coefficient,
        s=s, s_excess=max(0.0, s - 1.0), norm_match_abs=norm_difference,
        norm_match_relative=norm_difference / pnorm if pnorm else 0.0,
        projection_feasibility_residual=max(0.0, -dot_p),
        nonexpansion_excess=max(0.0, pnorm - rnorm),
        dot_error_estimate=dot_error, dot_sign_roundoff_ambiguous=(abs(dot) <= dot_error),
        **tolerances)
    diagnostics["numerical_gate_passed"] = bool(
        diagnostics["projection_feasibility_residual"] <= tolerances["projection_feasibility_tolerance"]
        and norm_difference <= tolerances["norm_match_tolerance"]
        and diagnostics["nonexpansion_excess"] <= tolerances["nonexpansion_tolerance"]
        and diagnostics["s_excess"] <= tolerances["s_excess_tolerance"])
    _require(all(isinstance(v, (bool, int)) or math.isfinite(v) for v in diagnostics.values()),
             "Nonfinite projection diagnostics")
    if not diagnostics["numerical_gate_passed"]:
        raise ArithmeticError("Gradient projection numerical gate failed: " + json.dumps(diagnostics, sort_keys=True))
    return {"projected": projected, "matched": matched, "diagnostics": diagnostics}


def validate_parameter_layout(model, shared_parameter_names, width):
    """Reject conditional/extra parameters and silent changes to shared order."""
    _require(tuple(shared_parameter_names) == SHARED_PARAMETER_NAMES, "Shared parameter name/order mismatch")
    named = dict(model.named_parameters())
    _require(tuple(named) == SHARED_PARAMETER_NAMES + HEAD_PARAMETER_NAMES, "Full parameter name/order mismatch")
    _require(named["mlp.6.weight"].ndim == 2 and named["mlp.6.weight"].shape[0] == 2 * width,
             "Wrong last-layer width")
    _require(tuple(named["mlp.6.bias"].shape) == (2 * width,), "Wrong last-layer bias")
    device = next(iter(named.values())).device
    for name, value in named.items():
        _require(value.dtype == torch.float32 and value.device == device and value.requires_grad,
                 "Model parameter dtype/device/trainability mismatch: " + name)
    return named


def endpoint_objective(model, endpoint_noise, mu64, width, forward_blocks):
    """Original float32 field; all endpoint loss arithmetic after it is float64."""
    _require(endpoint_noise.ndim == 2 and endpoint_noise.shape[1] == 2 * width
             and endpoint_noise.dtype == torch.float32, "Invalid endpoint noise")
    _require(mu64.shape == (width,) and mu64.dtype == torch.float64
             and mu64.device == endpoint_noise.device and not mu64.requires_grad, "Invalid fixed mu64")
    _finite(endpoint_noise, "endpoint_noise"); _finite(mu64, "mu64")
    time_zero = endpoint_noise.new_zeros((len(endpoint_noise), 1))
    h, _ = forward_blocks(model, endpoint_noise, time_zero, width)
    _require(h.dtype == torch.float32 and h.shape == (len(endpoint_noise), width), "Invalid endpoint field")
    error = endpoint_noise[:, :width].to(torch.float64) + h.to(torch.float64) - mu64
    return error.square().mean(dim=1).mean()


def compute_candidates(model, state, t, speed, endpoint_noise, mu64, width,
                       shared_parameter_names, forward_blocks, *, policy=None):
    """Compute all candidates without touching .grad, RNG, or parameters.

    Returned bundle: gH/gR/u/P/M are detached float32 tuples in shared-name
    order. output_grad contains the unchanged weighted output-head gradients.
    combined contains all three actual preclip shared gradients. diag consists
    only of JSON-compatible finite scalar values.
    """
    named = validate_parameter_layout(model, shared_parameter_names, width)
    device = next(iter(named.values())).device
    _require(state.ndim == 2 and state.shape[1] == 2 * width and speed.shape == state.shape,
             "Wrong training input shape")
    _require(t.shape == (len(state), 1) and endpoint_noise.shape == state.shape, "Wrong time/endpoint shape")
    for name, value in (("state", state), ("t", t), ("speed", speed), ("endpoint_noise", endpoint_noise)):
        _require(value.dtype == torch.float32 and value.device == device, name + " must use model float32/device")
        _require(not value.requires_grad, name + " must be a fixed input")
        _finite(value, name)
    _require(bool(((t >= 0) & (t <= 1)).all()), "Training times outside [0,1]")
    ph, pr = forward_blocks(model, state, t, width)
    _require(ph.dtype == pr.dtype == torch.float32, "Forward path changed dtype")
    lh, lr = F.mse_loss(ph, speed[:, :width]), F.mse_loss(pr, speed[:, width:])
    params = tuple(named.values())
    gh_all = torch.autograd.grad(lh, params, retain_graph=True)
    gr_all = torch.autograd.grad(lr, params)
    g0 = endpoint_objective(model, endpoint_noise, mu64, width, forward_blocks)
    u = tuple(value.detach() for value in torch.autograd.grad(g0, params[:len(SHARED_PARAMETER_NAMES)]))
    gh = tuple(value.detach() for value in gh_all[:len(SHARED_PARAMETER_NAMES)])
    gr = tuple(value.detach() for value in gr_all[:len(SHARED_PARAMETER_NAMES)])
    for value in gh + gr + u:
        _finite(value, "Computed gradient")
    # The two row partitions are the only task-specific parameters.
    output_grad = {}
    for name, hh, rr in zip(HEAD_PARAMETER_NAMES, gh_all[-2:], gr_all[-2:]):
        _require(bool((hh[width:] == 0).all()) and bool((rr[:width] == 0).all()),
                 "Output-head task isolation failed")
        output_grad[name] = (.5 * hh.detach() + .5 * rr.detach())
        _finite(output_grad[name], "Output gradient")
    projection = project_auxiliary(gr, u, policy=policy)
    pp, mm = projection["projected"], projection["matched"]
    combined = {arm: tuple(.5 * h + .5 * r for h, r in zip(gh, aux))
                for arm, aux in zip(ARMS, (gr, pp, mm))}
    diag = dict(projection["diagnostics"])
    h64, u64 = _flat64(gh), _flat64(u)
    diag.update(hidden_loss=float(lh.detach()), residual_loss=float(lr.detach()),
                endpoint_loss=float(g0.detach()), norm_h=_norm64(h64),
                dot_u_h=float(torch.sum(u64 * h64)), forward_count=2, autograd_count=3,
                rng_draw_count=0, output_head_isolation_verified=True)
    diag["cosine_u_h"] = _cosine(diag["dot_u_h"], diag["norm_u"], diag["norm_h"])
    heads64 = _flat64(tuple(output_grad.values()))
    for arm in ARMS:
        values64 = _flat64(combined[arm])
        diag[arm + "/combined_shared_norm"] = _norm64(values64)
        diag[arm + "/combined_all_parameter_norm"] = math.sqrt(float(
            torch.sum(values64.square()) + torch.sum(heads64.square())))
    _require(all(isinstance(v, (bool, int)) or math.isfinite(v) for v in diag.values()), "Nonfinite diagnostics")
    return dict(gH=gh, gR=gr, u=u, P=pp, M=mm, output_grad=output_grad,
                combined=combined, diag=diag, width=width,
                shared_parameter_names=SHARED_PARAMETER_NAMES)


def assign_gradients(model, bundle, arm):
    """Write one already-computed candidate, leaving clipping/Adam to the caller."""
    _require(arm in ARMS, "Unknown intervention arm")
    named = validate_parameter_layout(model, bundle["shared_parameter_names"], bundle["width"])
    for name, value in zip(SHARED_PARAMETER_NAMES, bundle["combined"][arm]):
        _require(value.shape == named[name].shape, "Shared gradient shape mismatch")
        named[name].grad = value.detach().clone()
    for name in HEAD_PARAMETER_NAMES:
        named[name].grad = bundle["output_grad"][name].detach().clone()

