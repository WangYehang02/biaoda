"""CPU mathematical checks for candidate construction, RNG pairing and frozen head.

No AE/flow fitting and no datasets or labels are read. Run in the same Python
environment and with the same DETECTOR_ROOT / STUDY_CODE / FOLLOWUP_CODE as the runner.
"""

import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

import optimize_residuals as candidate
sys.path.insert(0, str(candidate.reference.ROOT / "backbone"))
from fmgad.detector import ResFlowGAD
from fmgad.geometry_polarity import GeometryState, score_geometry
from fmgad.graph_polarity import midrank
from fmgad.models.flow_matching import MLPFlowMatching
from fmgad.residuals import compute_dual_residuals_with_degree


def main():
    torch.set_num_threads(1)
    torch.manual_seed(149)
    n, width = 19, 3
    x = torch.randn(n, 5)
    h = x[:, :width].clone()
    raw_edge = torch.stack((torch.arange(n - 1), torch.arange(1, n)))
    added = torch.stack((torch.arange(2, n), torch.zeros(n - 2, dtype=torch.long)))
    augmented = torch.cat((raw_edge, added), dim=1)
    detector = SimpleNamespace(compute_dual_residuals_with_degree=compute_dual_residuals_with_degree)

    class Toy:
        _normalize_clip_with_stats = ResFlowGAD._normalize_clip_with_stats
        corrected_flow = True
        _flow_statistics = None
        residual_mode = "legacy"
        hid_dim = width
        residual_scale = 10.0
        gate_module = SimpleNamespace(bias=torch.tensor(2.0), sharpness=torch.tensor(1.3132617))

        def _build_z(self, values, edge):
            rg, rl, degree = detector.compute_dual_residuals_with_degree(h, augmented)
            gate = torch.sigmoid((degree - self.gate_module.bias) * self.gate_module.sharpness)
            residual = (gate * rl + (1 - gate) * rg) * self.residual_scale
            return torch.cat((h, residual), 1), h, residual

    model = Toy()
    joint, _, _ = model._build_z(x, raw_edge)
    original = model._normalize_clip_with_stats(joint)[0]
    runtime = dict(model=model, graph=SimpleNamespace(x=x, edge_index=raw_edge), detector=detector)
    captured = dict(h=h, edge=augmented, outputs=compute_dual_residuals_with_degree(h, augmented))
    targets, metadata = candidate.make_targets(runtime, original, h, candidate.ARMS, captured)
    for value in targets.values():
        assert torch.equal(value[:, :width], original[:, :width])
        assert torch.isfinite(value).all()
    assert torch.equal(targets["duplicate_h"][:, :width], targets["duplicate_h"][:, width:])
    assert metadata["innovation"]["remaining_energy_fraction"] < 1
    repeated, repeated_metadata = candidate.make_targets(runtime, original, h, ["pregraph"])
    assert torch.equal(repeated["pregraph"], targets["pregraph"])
    assert repeated_metadata["pregraph"]["projection_sha256"] == metadata["pregraph"]["projection_sha256"]
    rg, rl, aug_degree = compute_dual_residuals_with_degree(h, augmented)
    original_degree = torch.bincount(raw_edge[1], minlength=n).float().unsqueeze(1)
    gate = torch.sigmoid((original_degree - 2) * model.gate_module.sharpness)
    expected = model._normalize_clip_with_stats((gate * rl + (1 - gate) * rg) * 10)[0]
    assert torch.equal(expected, targets["raw_degree"][:, width:])
    stable = candidate.stable_local(x, raw_edge)
    expected_local = compute_dual_residuals_with_degree(x, raw_edge, stable=True)[1]
    assert torch.equal(stable, expected_local)
    assert aug_degree[0] > original_degree[0]
    identity_capture = dict(h=h, edge=raw_edge, outputs=compute_dual_residuals_with_degree(h, raw_edge))
    identity_targets, identity_metadata = candidate.make_targets(runtime, original, h, ["raw_degree"], identity_capture)
    assert torch.equal(identity_targets["raw_degree"], original)
    assert identity_metadata["raw_degree"]["counterfactual_identical"]
    # In each arm the batch builder consumes an identical shape, hence the same
    # row IDs, independent block noise, time draw, and H target/speed.
    batch_reference = None
    for arm, target in targets.items():
        batch = candidate.historical.batch_at(target, candidate.reference.generator(210001, target), 11)
        signature = (batch[0][:, :width], batch[1], batch[2][:, :width])
        if batch_reference is None:
            batch_reference = signature
        else:
            assert all(torch.equal(a, b) for a, b in zip(signature, batch_reference))
    parent, hidden = candidate.paired_initialization(dict(MLPFlowMatching=MLPFlowMatching), width, 1, "cpu")
    z = torch.randn(7, 2 * width)
    z[:, width:] = 0
    t = torch.rand(7, 1)
    with torch.no_grad():
        projected_error = float((parent(z, t)[:, :width] - hidden(z[:, :width], t)).abs().max())
        assert projected_error < 2e-7
    # Exercise angular and magnitude heads, including flip/keep and fallback.
    raw = np.array([1., 3., 3., 5., 2., 7.])
    degree = np.array([1, 3, 0, 5, 8, 2])
    fixed_error = 0.0
    cases = 0
    for kind in ("angular", "magnitude"):
        for prior in (midrank(raw), midrank(-raw), np.full(len(raw), 0.5)):
            geom = GeometryState(prior, degree, midrank(degree),
                                 dict(reference_type=kind, graph_predictability=0.8,
                                      predictability_cutoff=0.1, radial_share=0.8),
                                 midrank(np.arange(len(raw))))
            for values in (raw, np.ones(len(raw))):
                expected_score, anchor = score_geometry(values, geom)
                actual = candidate.fixed_head(values, prior, geom.degree_rank, geom.feature_anchor, anchor)
                error = float(np.max(np.abs(expected_score - actual)))
                fixed_error = max(fixed_error, error)
                assert error < 1e-12
                cases += 1
    print(json.dumps(dict(status="passed", device="cpu", labels_read=False, training_updates=0,
                          target_constructions=list(targets), hidden_target_unchanged=True,
                          shared_hidden_noise_and_time=True, projection_deterministic=True,
                          raw_degree_uses_original_edges=True,
                          raw_degree_identity_exactly_reuses_joint=True,
                          innovation_remaining_energy_fraction=metadata["innovation"]["remaining_energy_fraction"],
                          parent_projection_max_abs=projected_error,
                          frozen_head_cases=cases, frozen_head_max_abs=fixed_error), indent=2))


if __name__ == "__main__":
    main()
