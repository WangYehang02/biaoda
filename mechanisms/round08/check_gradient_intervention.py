"""Fixed synthetic R08 QA. No graph, labels, trained weights or real scores."""

import argparse
import ast
import copy
import datetime
import hashlib
import json
from pathlib import Path

import torch

import gradient_intervention as gi


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def definitions(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    chosen = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    assert {node.name for node in chosen} == set(names)
    exec(compile(ast.Module(body=chosen, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def run(device, workspace):
    torch.set_num_threads(2)
    records = []
    policy = gi.load_policy()

    def check(name, assertion, **details):
        assert bool(assertion), name
        records.append(dict(name=name, passed=True, **details))

    def pair(r, u):
        rr = tuple(torch.tensor(x, dtype=torch.float32, device=device) for x in r)
        uu = tuple(torch.tensor(x, dtype=torch.float32, device=device) for x in u)
        return rr, uu, gi.project_auxiliary(rr, uu, policy=policy)

    for name, r, u in [
        ("u_zero", [[-1., 2., -0.]], [[0., 0., 0.]]),
        ("r_zero", [[0., 0.]], [[3., -2.]]),
        ("positive_dot", [[1., 2.]], [[1., 0.]]),
        ("orthogonal", [[1., 2.]], [[2., -1.]]),
    ]:
        rr, uu, got = pair(r, u)
        check(name + "_exact_clone", all(torch.equal(a, b) and torch.equal(a.view(torch.int32), b.view(torch.int32))
                                          for key in ("projected", "matched") for a, b in zip(rr, got[key])))
        check(name + "_inactive", not got["diagnostics"]["projection_active"] and got["diagnostics"]["s"] == 1.0)
    rr, uu, got = pair([[-1., 2.]], [[1., 0.]])
    check("analytic_projection", torch.equal(got["projected"][0], torch.tensor([0., 2.], device=device)))
    check("analytic_norm_match", got["diagnostics"]["norm_match_abs"] <= got["diagnostics"]["norm_match_tolerance"])
    _, _, got = pair([[-3., -6.]], [[1., 2.]])
    check("antiparallel_zero", torch.equal(got["projected"][0], torch.zeros(2, device=device)) and got["diagnostics"]["s"] == 0.0)

    cpu_rng = torch.Generator().manual_seed(6020808)
    stress = []
    for scale in (1e-38, 1e-30, 1., 1e30):
        for _ in range(12):
            r = (torch.randn(257, generator=cpu_rng) * scale).to(device)
            u = ((-.2 * r.cpu()) + torch.randn(257, generator=cpu_rng) * scale).to(device)
            got = gi.project_auxiliary((r[:31], r[31:]), (u[:31], u[31:]), policy=policy)
            stress.append(got["diagnostics"])
    check("fixed_scale_stress", all(x["numerical_gate_passed"] for x in stress), cases=len(stress))
    check("fixed_scale_active_coverage", any(x["projection_active"] for x in stress))
    for bad in (float("nan"), float("inf")):
        try:
            pair([[bad]], [[1.]])
        except ValueError:
            records.append(dict(name="nonfinite_rejected_" + str(bad), passed=True))
        else:
            raise AssertionError("Nonfinite gradient accepted")

    source_model = workspace / "detector/backbone/fmgad/models/flow_matching.py"
    source_blocks = workspace / "study/residual.py"
    ns = definitions(source_model, ["MLPFlowMatching", "PositionalEmbedding"], {"torch": torch, "nn": torch.nn})
    block_ns = definitions(source_blocks, ["forward_blocks"], {"torch": torch, "F": torch.nn.functional})
    forward_blocks = block_ns["forward_blocks"]
    torch.manual_seed(6020811)
    model = ns["MLPFlowMatching"](6, dim_t=8).to(device)
    width, count = 3, 11
    local = torch.Generator(device=device).manual_seed(913)
    state = torch.randn(count, 6, generator=local, device=device)
    speed = torch.randn(count, 6, generator=local, device=device)
    t = torch.rand(count, 1, generator=local, device=device)
    endpoint = torch.randn(count, 6, generator=local, device=device)
    mu = torch.tensor([1. + 2. ** -30, -.2 + 2. ** -31, .4], dtype=torch.float64, device=device)
    state_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    global_before, local_before = torch.get_rng_state().clone(), local.get_state().clone()
    got = gi.compute_candidates(model, state, t, speed, endpoint, mu, width,
                                gi.SHARED_PARAMETER_NAMES, forward_blocks, policy=policy)
    check("compute_no_rng", torch.equal(global_before, torch.get_rng_state()) and torch.equal(local_before, local.get_state()))
    check("compute_no_state_change", all(torch.equal(value, model.state_dict()[key]) for key, value in state_before.items()))
    check("compute_no_grad_side_effect", all(value.grad is None for value in model.parameters()))
    check("fixed_operation_budget", got["diag"]["forward_count"] == 2 and got["diag"]["autograd_count"] == 3)

    ref = copy.deepcopy(model)
    h, r = forward_blocks(ref, state, t, width)
    lh = torch.mean((h - speed[:, :width]).square())
    lr = torch.mean((r - speed[:, width:]).square())
    hh = torch.autograd.grad(lh, tuple(ref.parameters()), retain_graph=True)
    rr = torch.autograd.grad(lr, tuple(ref.parameters()))
    fh, _ = forward_blocks(ref, endpoint, endpoint.new_zeros(count, 1), width)
    loss0 = (endpoint[:, :width].double() + fh.double() - mu).square().mean(dim=1).mean()
    uu = torch.autograd.grad(loss0, tuple(ref.parameters())[:12])
    check("endpoint_loss_exact_float64", got["diag"]["endpoint_loss"] == float(loss0.detach()))
    wrong0 = (endpoint[:, :width].double() + fh.double() - mu.float().double()).square().mean()
    check("mu_low_bits_retained", float(loss0.detach()) != float(wrong0.detach()))
    check("autograd_components_exact", all(torch.equal(a, b) for key, expected in
                                           (("gH", hh[:12]), ("gR", rr[:12]), ("u", uu))
                                           for a, b in zip(got[key], expected)))
    check("head_gradients_exact", all(torch.equal(got["output_grad"][name], .5 * a + .5 * b)
                                      for name, a, b in zip(gi.HEAD_PARAMETER_NAMES, hh[-2:], rr[-2:])))
    for arm in gi.ARMS:
        gi.assign_gradients(model, got, arm)
        named = dict(model.named_parameters())
        check("assigned_shared_" + arm, all(torch.equal(named[name].grad, value) for name, value in
                                             zip(gi.SHARED_PARAMETER_NAMES, got["combined"][arm])))
        check("assigned_head_" + arm, all(torch.equal(named[name].grad, got["output_grad"][name])
                                           for name in gi.HEAD_PARAMETER_NAMES))
    try:
        gi.validate_parameter_layout(model, list(reversed(gi.SHARED_PARAMETER_NAMES)), width)
    except ValueError:
        records.append(dict(name="wrong_shared_order_rejected", passed=True))
    else:
        raise AssertionError("Wrong shared order accepted")

    # Zero heads make all shared derivatives zero, while task-specific biases
    # still receive nonzero gradients. All arms then have identical Adam steps.
    model0 = copy.deepcopy(ref)
    with torch.no_grad():
        model0.mlp[6].weight.zero_(); model0.mlp[6].bias.zero_()
    states = []
    for arm in gi.ARMS:
        candidate = copy.deepcopy(model0)
        optimizer = torch.optim.Adam(candidate.parameters(), lr=.0025, betas=(.9, .999), eps=1e-8)
        bundle = gi.compute_candidates(candidate, state, t, speed, endpoint, mu, width,
                                       gi.SHARED_PARAMETER_NAMES, forward_blocks, policy=policy)
        check("zero_shared_inactive_" + arm, not bundle["diag"]["projection_active"])
        gi.assign_gradients(candidate, bundle, arm)
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), .5, error_if_nonfinite=True)
        optimizer.step()
        states.append({k: v.detach().clone() for k, v in candidate.state_dict().items()})
    check("same_initial_no_conflict_adam_exact", all(torch.equal(states[0][key], state_i[key])
                                                   for state_i in states[1:] for key in states[0]))
    return dict(status="passed", device=device, torch_version=torch.__version__, tests=records,
                fixed_stress_diagnostics=stress, example_diags=got["diag"],
                source_model_sha256=sha(source_model), source_forward_blocks_file_sha256=sha(source_blocks),
                new_real_fits=0, new_real_model_forwards=0, labels_read=False,
                synthetic_optimizer_steps=3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workspace", default=str(Path(__file__).resolve().parents[2]))
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(path)
    result = run(args.device, Path(args.workspace))
    result.update(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  code_sha256=sha(gi.__file__), checker_sha256=sha(__file__),
                  policy_sha256=sha(gi.POLICY_PATH))
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(status=result["status"], tests=len(result["tests"]), output=str(path))))


if __name__ == "__main__":
    main()
