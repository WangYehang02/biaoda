"""Small numerical checks; numpy only, no data, models, labels or training."""

import json
from pathlib import Path
import sys

import numpy as np

from diagnose_residuals import compare, normalize


def main():
    rng = np.random.Generator(np.random.PCG64(271828))
    h = rng.normal(size=(1009, 11)) * np.geomspace(.2, 5, 11) + rng.normal(size=(1, 11))
    glob = h - h.mean(0)
    exact = compare(normalize(glob), normalize(h))["max_abs_difference"]
    assert exact < 1e-12, exact
    errors, epsilon_bounds = {}, {}
    for scale in (.1, 1., 10.):
        error = compare(normalize(scale * glob), normalize(glob))["max_abs_difference"]
        # N_eps(c R) = R / (std(R) + eps/c), before the common clipping.
        rhs = glob / (glob.std(0, ddof=1) + 1e-8 / scale)
        oracle_error = float(np.max(np.abs(normalize(scale * glob) - np.clip(rhs, -10, 10))))
        assert oracle_error < 1e-12, oracle_error
        assert error < 2e-6, error
        errors[str(scale)] = error
        epsilon_bounds[str(scale)] = oracle_error
    # A two-copy Gaussian target provides a second independent noisy observation.
    # Posterior variance: (1/sigma_z^2 + copies*t^2/(1-t)^2)^(-1).
    posterior = []
    for t in (0., .15, .5, .85):
        one = 1. / (1. + t*t / (1.-t)**2)
        two = 1. / (1. + 2*t*t / (1.-t)**2)
        assert two <= one and (t != 0 or two == one)
        posterior.append({"t": t, "one_observation_posterior_variance": one,
                          "two_observation_posterior_variance": two})
    # Nullspace example: a global averaging encoder erases opposite perturbations.
    average = np.ones((4, 4)) / 4
    delta = np.array([1., -1., 2., -2.])[:, None]
    local = np.eye(4) - np.roll(np.eye(4), 1, axis=1)
    assert np.linalg.norm(local @ delta) > 0
    assert np.linalg.norm(local @ average @ delta) == 0
    result = {"status": "pass", "global_identity_max_abs": exact,
              "positive_scaling_errors_with_epsilon": errors,
              "epsilon_formula_max_abs_errors": epsilon_bounds,
              "duplicate_target_gaussian_posterior": posterior,
              "erased_mode_local_residual": 0., "labels_read": False,
              "scope": "Formula checks only; no real-graph detection claim."}
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if len(sys.argv) > 1:
        output = Path(sys.argv[1])
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text)


if __name__ == "__main__":
    main()
