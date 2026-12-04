"""Numerically verify the Gaussian spectral formula and contextual ranking example."""

import csv
from math import erf, sqrt
from pathlib import Path

import numpy as np


def cdf(value):
    return (1 + erf(value / sqrt(2))) * .5


def verify_euler():
    for lam in (0.001, 0.1, 1., 10., 100.):
        for k in (1, 2, 5, 20, 100):
            t = np.linspace(0, 1, k + 1)
            rate = (-(1 - t[:-1]) + lam * t[:-1]) / ((1 - t[:-1]) ** 2 + lam * t[:-1] ** 2)
            euler = np.prod(1 + rate / k) ** 2 / lam
            theta = np.arctan2(np.sqrt(lam) * t, 1 - t)
            formula = np.prod(np.cos(np.diff(theta)) ** 2)
            np.testing.assert_allclose(euler, formula, atol=1e-12, rtol=1e-12)


def contextual():
    rng = np.random.default_rng(39971)
    n = 500_000
    ea, en = rng.normal(size=(2, n))
    ca, cn = rng.choice((-1, 1), size=(2, n))
    rows = []
    for strength in (0.5, 1., 2.):
        z_a, z_n = -strength * ca + ea, strength * cn + en
        for contamination in (0., .1, .25, .5, .65):
            global_auc = (abs(z_a) > abs(z_n)).mean()
            mean_a = (1 - 2 * contamination) * strength * ca
            mean_n = (1 - 2 * contamination) * strength * cn
            conditional_auc = (abs(z_a - mean_a) > abs(z_n - mean_n)).mean()
            p = cdf(sqrt(2) * (1 - 2 * contamination) * strength)
            q = cdf(sqrt(2) * strength)
            exact = p * q + (1 - p) * (1 - q)
            assert abs(conditional_auc - exact) < .004 and abs(global_auc - .5) < .004
            rows.append(dict(a_over_sigma=strength, contamination=contamination, exact_auc=exact,
                             simulated_auc=float(conditional_auc), global_auc=float(global_auc)))
    return rows


def main():
    verify_euler()
    rows = contextual()
    path = Path(__file__).resolve().parent / "results" / "contextual_theory_check.csv"
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"25 spectral identities verified. {len(rows)} contextual simulations match the formula.")


if __name__ == "__main__":
    main()
