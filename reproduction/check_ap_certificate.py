"""AP interval for fixed evaluated labels, with a deterministic synthetic check."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


def ap_score_interval(labels, lower, upper):
    """Return bounds for threshold-based AP for scores in closed intervals.

    Supply valid score enclosures for the evaluated nodes only. This is an
    evaluation function: determining the score enclosures can remain label-free.
    """
    labels = np.asarray(labels)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if labels.ndim != 1 or lower.shape != labels.shape or upper.shape != labels.shape:
        raise ValueError("Expected aligned one-dimensional label and endpoint arrays")
    if not np.isin(labels, [0, 1]).all() or not (labels == 1).any():
        raise ValueError("Expected binary evaluation labels and at least one positive")
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or (lower > upper).any():
        raise ValueError("Expected finite closed intervals with lower <= upper")

    positive = labels == 1
    low_pos, high_pos = lower[positive], upper[positive]

    def count_ge(values, thresholds):
        ordered = np.sort(values)
        return len(ordered) - np.searchsorted(ordered, thresholds, side="left")

    definite_pos = 1 + count_ge(low_pos, high_pos) - (low_pos == high_pos).astype(int)
    # The possible count includes the queried node for every nonempty interval.
    possible_pos = count_ge(high_pos, low_pos)
    definite_neg = count_ge(lower[~positive], high_pos)
    possible_neg = count_ge(upper[~positive], low_pos)
    low = np.mean(definite_pos / (definite_pos + possible_neg))
    high = np.mean(possible_pos / (possible_pos + definite_neg))
    return float(low), float(high)


def threshold_ap(labels, scores):
    """Independent threshold sweep over score groups, storing no pair data."""
    ordered = sorted(zip(scores, labels), reverse=True)
    positives = sum(labels)
    seen = hits = 0
    weighted_precisions = []
    for _, group in itertools.groupby(ordered, key=lambda item: item[0]):
        group = list(group)
        group_hits = sum(y for _, y in group)
        hits += group_hits
        seen += len(group)
        weighted_precisions.append(group_hits * hits / seen)
    return sum(weighted_precisions) / positives


def validate():
    rng = np.random.default_rng(20261203)
    fixtures = [([1], [0], [0]), ([1, 0, 1, 0], [0, 0, 1, 1], [0, 0, 1, 1]),
                ([1, 0, 0], [0, 1, 1], [1, 2, 2]), ([1, 1, 1], [0, 0, 0], [2, 2, 2])]
    for _ in range(180):
        count = int(rng.integers(2, 8))
        labels = rng.integers(0, 2, size=count)
        labels[0] = 1
        lower = rng.integers(-3, 4, size=count)
        upper = lower + rng.integers(0, 5, size=count)
        fixtures.append((labels.tolist(), lower.tolist(), upper.tolist()))

    trials = tie_trials = 0
    worst_slack = 0.0
    for labels, low, high in fixtures:
        bound = ap_score_interval(labels, low, high)
        assert 0 <= bound[0] <= bound[1] <= 1
        options = [sorted({a, (a + b) / 2, b}) for a, b in zip(low, high)]
        for scores in itertools.product(*options):
            observed = threshold_ap(labels, scores)
            worst_slack = max(worst_slack, bound[0] - observed, observed - bound[1])
            assert bound[0] - 2e-15 <= observed <= bound[1] + 2e-15
            trials += 1
            tie_trials += len(set(scores)) < len(scores)
        center = [(a + b) / 2 for a, b in zip(low, high)]
        baseline = average_precision_score(labels, center)
        assert abs(threshold_ap(labels, center) - baseline) < 2e-15
        assert max(abs(limit - baseline) for limit in ap_score_interval(labels, center, center)) < 2e-15

    failures = [([0, 0], [0, 0], [1, 1]), ([1, 0], [1, 0], [0, 1]),
                ([1], [float("nan")], [1]), ([1, 2], [0, 0], [1, 1])]
    for invalid in failures:
        try:
            ap_score_interval(*invalid)
        except ValueError:
            continue
        raise AssertionError(f"Invalid input accepted: {invalid}")
    return {"status": "synthetic_certificate_checks_passed", "fixtures": len(fixtures),
            "score_vectors_checked": trials, "vectors_with_ties": tie_trials,
            "exact_width_zero_checks_against_sklearn": len(fixtures), "invalid_inputs_checked": len(failures),
            "maximum_float64_excess": worst_slack, "real_graphs_evaluated": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    path = parser.parse_args().output
    report = json.dumps(validate(), indent=2) + "\n"
    if path is not None:
        path.write_text(report, encoding="utf-8")
    print(report, end="")
