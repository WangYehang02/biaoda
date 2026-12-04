"""Replay spectral evidence and synthetic witnesses with the Python standard library."""

import argparse
from collections import defaultdict
import csv
import gzip
from itertools import product
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "reference_theory"
ATOL = 5e-12
GRAPH_FLOOR = 1e-10
TOY_STEPS = (1, 2, 5, 10, 20, 40, 80, 160)
GRAPH_STEPS = TOY_STEPS[:-1]
TOY_EIGENVALUES = (0.04, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 10.0, 25.0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fraction(value, steps):
    """Return the posterior factor, preceding Euler factor, and total retention."""
    angles = [math.atan2(t * math.sqrt(value), 1 - t)
              for t in (j / steps for j in range(steps))]
    preceding = math.prod(math.cos(right - left) ** 2
                          for left, right in zip(angles, angles[1:]))
    odds = value * (steps - 1) ** 2
    posterior = odds / (1 + odds)
    return posterior, preceding, posterior * preceding


def scalar_euler(value, steps):
    state = 1.0
    for j in range(steps):
        t = j / steps
        variance = (1 - t) ** 2 + value * t**2
        state += (value * t - (1 - t)) * state / (variance * steps)
    return state**2 / value


def csv_rows(path, fields):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == list(fields), f"Unexpected fields in {path.name}")
        for row in reader:
            require(set(row) == set(fields) and all(row.values()), f"Incomplete row in {path.name}")
            yield row


def read_spectra():
    synthetic, graph = defaultdict(list), defaultdict(list)
    for row in csv_rows(EVIDENCE / "gaussian_spectra.csv", ("steps", "eigenvalue", "oracle", "mlp")):
        steps, eigenvalue = int(row["steps"]), float(row["eigenvalue"])
        oracle, mlp = float(row["oracle"]), float(row["mlp"])
        require(math.isfinite(oracle) and math.isfinite(mlp) and 0 <= oracle <= 1 and mlp >= 0,
                "Invalid Gaussian calibration retention")
        synthetic[(steps, eigenvalue)].append((oracle, mlp))
    expected_grid = set(product(TOY_STEPS, TOY_EIGENVALUES))
    require(set(synthetic) == expected_grid and all(len(x) == 5 for x in synthetic.values()),
            "The calibration grid must contain five records per step count and direction")

    for row in csv_rows(EVIDENCE / "graph_gaussian_surrogates.csv", ("steps", "eigenvalue", "oracle")):
        steps, eigenvalue = int(row["steps"]), float(row["eigenvalue"])
        oracle = float(row["oracle"])
        require(math.isfinite(eigenvalue) and math.isfinite(oracle) and 0 <= oracle <= 1,
                "Invalid real-graph surrogate retention")
        graph[steps].append((eigenvalue, oracle))
    require(set(graph) == set(GRAPH_STEPS) and {len(rows) for rows in graph.values()} == {984},
            "The surrogate grid must contain 984 directions at each step count")
    expected_values = sorted(value for value, _ in graph[1])
    require(all(sorted(value for value, _ in rows) == expected_values for rows in graph.values()),
            "The surrogate direction multiset changed between step counts")
    return synthetic, graph


def check_spectra(output):
    synthetic, graph = read_spectra()
    differences, recurrence_differences, summary = [], [], []
    for (steps, eigenvalue), records in sorted(synthetic.items()):
        posterior, preceding, retained = fraction(eigenvalue, steps)
        differences.extend(abs(retained - oracle) for oracle, _ in records)
        recurrence_differences.append(abs(retained - scalar_euler(eigenvalue, steps)))
        reciprocal = fraction(1 / eigenvalue, steps)[2]
        require(abs(retained - reciprocal) <= ATOL, "Reciprocal-spectrum retention mismatch")
        if steps == 1:
            require(retained == 0, "One oracle step must retain zero variance")
        if steps == 2:
            require(abs(retained - eigenvalue / (1 + eigenvalue) ** 2) <= ATOL,
                    "Two-step retention differs from its closed form")
        posterior_loss, earlier_loss = 1 - posterior, posterior * (1 - preceding)
        require(abs(1 - retained - posterior_loss - earlier_loss) <= ATOL,
                "Final loss does not split into posterior and earlier terms")
        summary.append({"steps": steps, "eigenvalue": eigenvalue, "oracle_retention": retained,
                        "calibration_oracle_median": median(x[0] for x in records),
                        "fitted_mlp_median": median(x[1] for x in records),
                        "posterior_loss": posterior_loss, "earlier_step_loss": earlier_loss})
    floor_count = 0
    for steps, records in graph.items():
        for eigenvalue, archived in records:
            floor_count += eigenvalue < GRAPH_FLOOR
            effective_value = max(eigenvalue, GRAPH_FLOOR)
            retained = fraction(effective_value, steps)[2]
            differences.append(abs(retained - archived))
            recurrence_differences.append(abs(retained - scalar_euler(effective_value, steps)))

    require(floor_count == 2072, "Unexpected number of floored graph directions")
    require(max(differences) <= ATOL and max(recurrence_differences) <= ATOL,
            "Spectrum replay differs from the archived value or an independent scalar recurrence")
    with (output / "gaussian_stage_losses.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return {"gaussian_rows": 400, "graph_surrogate_rows": 6888, "rows_with_applied_floor": floor_count,
            "max_archived_ratio_error": max(differences), "max_scalar_euler_error": max(recurrence_differences),
            "summary_rows": len(summary)}


def posterior_moments(t, value):
    points, prior = (-2.0, -0.3, 1.25, 2.0), (0.1, 0.2, 0.4, 0.3)
    logits = [math.log(w) - 0.5 * ((value - t * x) / (1 - t)) ** 2
              for x, w in zip(points, prior)]
    shift = max(logits)
    weights = [math.exp(logit - shift) for logit in logits]
    normalizer = math.fsum(weights)
    center = math.fsum(x * w for x, w in zip(points, weights)) / normalizer
    variance = math.fsum(w * (x - center) ** 2 for x, w in zip(points, weights)) / normalizer
    return center, variance


def check_posterior():
    cases = list(product((0.0, 0.05, 0.3, 0.6, 0.85), (-0.5, 0.0, 0.5, 1.0)))
    step = 1e-6
    for t, value in cases:
        numeric = (posterior_moments(t, value + step)[0] - posterior_moments(t, value - step)[0]) / (2 * step)
        expected = t * posterior_moments(t, value)[1] / (1 - t)**2
        require(abs(numeric - expected) < 1e-7, "Synthetic posterior derivative disagreement")
    return len(cases)


def smoothing_matrix(n, edges, alpha):
    require(0 <= alpha <= 1 and all(len(edge) == 2 for edge in edges), "Invalid smoothing fixture")
    matrix = [[float(i == j) for j in range(n)] for i in range(n)]
    if not edges or alpha == 0:
        return matrix
    counts = [[0] * n for _ in range(n)]
    for source, destination in edges:
        require(0 <= source < n and 0 <= destination < n, "Edge endpoint outside the fixture")
        counts[destination][source] += 1
    return [[(1 - alpha) * weight + alpha * count / max(sum(incoming), 1)
             for weight, count in zip(identity, incoming)]
            for identity, incoming in zip(matrix, counts)]


def multiply(matrix, vector):
    return [math.fsum(weight * value for weight, value in zip(row, vector)) for row in matrix]


def valid_vector(values, length):
    require(len(values) == length and all(math.isfinite(x) for x in values), "Invalid fixture vector")


def compare(actual, expected):
    valid_vector(expected, len(actual))
    require(all(abs(left - right) <= ATOL for left, right in zip(actual, expected)),
            "Portable formula disagrees with the recorded implementation witness")


def mids(scores):
    return [(sum(other < value for other in scores) + (sum(other == value for other in scores) - 1) / 2)
            / (len(scores) - 1) for value in scores]


def interval_rank_radius(scores, radius):
    intervals = [(value - error, value + error) for value, error in zip(scores, radius)]
    return [(sum(lo <= other_hi and other_lo <= hi for other_lo, other_hi in intervals) - 1) / (len(scores) - 1)
            for lo, hi in intervals]


def magnitude_base(ranks, case):
    eta = case["eta"]
    weight = eta**2
    degree = [1 - d if eta < 0 else d for d in case["degree"]]
    return [(r + 0.05 * reference + weight * d) / (1.05 + weight)
            for r, reference, d in zip(ranks, case["reference"], degree)]


def fixed_scores(values, case):
    branch = case["branch"]
    if branch == "reference_fallback":
        return case["reference"]
    ranked = mids(values)
    if branch == "raw_fallback":
        return ranked
    oriented = [1 - rank for rank in ranked] if case["flip"] else ranked
    if branch == "angular":
        return [(r + p) / 2 for r, p in zip(oriented, case["reference"])]
    base = magnitude_base(oriented, case)
    f = case["feature_weight"]
    return [(1 - f) * r + f * t for r, t in zip(mids(base), case["feature"])] if f > 0 else base


def fixed_radius(case):
    branch, values = case["branch"], case["initial"]
    ranks = mids(values)
    delta = interval_rank_radius(values, case["radius"])
    if branch == "reference_fallback":
        return [0.0] * len(values)
    if branch == "raw_fallback":
        return delta
    if branch == "angular":
        return [x / 2 for x in delta]
    base_radius = [x / (1.05 + case["eta"]**2) for x in delta]
    f = case["feature_weight"]
    if f == 0:
        return base_radius
    oriented = [1 - rank for rank in ranks] if case["flip"] else ranks
    delta_base = interval_rank_radius(magnitude_base(oriented, case), base_radius)
    return [(1 - f) * x for x in delta_base]


def check_witnesses():
    with gzip.open(EVIDENCE / "synthetic_witnesses.json.gz", mode="rt", encoding="utf-8") as handle:
        document = json.load(handle)
    require(set(document) == {"schema_version", "smoothing", "fixed_head"} and document["schema_version"] == 1,
            "Unknown witness schema")
    smooth_count = 0
    for batch in document["smoothing"]:
        n = len(batch["radius"])
        radius = batch["radius"]
        valid_vector(radius, n)
        require(all(x >= 0 for x in radius), "Smoothing radius must be nonnegative")
        matrix = smoothing_matrix(n, batch["edges"], batch["alpha"])
        bound = multiply(matrix, radius)
        compare(bound, batch["observed_radius"])
        require(len(batch["signed_outputs"]) == 2**n, "Incomplete sign grid")
        for signs, observed in zip(product((-1.0, 1.0), repeat=n), batch["signed_outputs"]):
            predicted = multiply(matrix, [s * r for s, r in zip(signs, radius)])
            compare(predicted, observed)
            require(all(abs(x) <= eps + ATOL for x, eps in zip(predicted, bound)), "Smoothing budget failed")
            smooth_count += 1

    branches = defaultdict(int)
    for case in document["fixed_head"]:
        n, branch = len(case["initial"]), case["branch"]
        require(n >= 2 and branch in ("reference_fallback", "raw_fallback", "angular", "magnitude"),
                "Invalid head fixture shape or branch")
        for key in ("initial", "radius", "perturbed", "reference", "degree", "feature"):
            valid_vector(case[key], n)
        require(all(0 <= rank <= 1 for key in ("reference", "degree", "feature") for rank in case[key])
                and -1 <= case["eta"] <= 1 and 0 <= case["feature_weight"] <= 1,
                "Invalid frozen rank or coefficient")
        require(all(e >= 0 and abs(a - b) <= e + ATOL
                    for a, b, e in zip(case["initial"], case["perturbed"], case["radius"])),
                "Invalid score interval in head witness")
        original, perturbed = fixed_scores(case["initial"], case), fixed_scores(case["perturbed"], case)
        compare(original, case["observed_initial"])
        compare(perturbed, case["observed_perturbed"])
        require(all(abs(b - a) <= e + ATOL for a, b, e in zip(original, perturbed, fixed_radius(case))),
                "Synthetic fixed-head radius failed")
        branches[branch] += 1
    require(smooth_count == 192 and dict(branches) == {
        "reference_fallback": 24, "raw_fallback": 24, "angular": 48, "magnitude": 144},
        "Incomplete release witness coverage")
    return {"smoothing_witnesses": smooth_count, "fixed_head_witnesses": sum(branches.values()),
            "by_fixed_branch": dict(branches)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    validation = {"status": "passed", "spectrum": check_spectra(out),
                  "posterior_derivative_cases": check_posterior(), "synthetic": check_witnesses()}
    text = json.dumps(validation, indent=2, allow_nan=False)
    (out / "reference_theory_validation.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
