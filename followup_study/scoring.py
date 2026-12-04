import numpy as np
from scipy.stats import rankdata


def midrank(values):
    return (rankdata(values) - 1) / max(1, len(values) - 1)


def fixed_head(raw, reference, degree_rank, feature, anchor):
    """Use the original geometry equations with the anchor's decision and weights."""
    decision = anchor["decision"]
    if decision == "reference_fallback":
        return reference
    if decision == "raw_fallback":
        return midrank(raw)
    angular = anchor["reference_type"] == "angular"
    raw = np.asarray(raw, dtype=np.float64)
    rank = midrank(raw)
    if anchor["flipped"]:
        rank = midrank(-raw) if angular else 1 - rank
    if angular:
        return .5 * (rank + reference)
    correlation = anchor["degree_agreement"]
    weight = correlation**2
    degree = 1 - degree_rank if correlation < 0 else degree_rank
    score = (rank + .05 * reference + weight * degree) / (1.05 + weight)
    feature_weight = anchor["feature_weight"]
    if feature_weight > 0:
        score = (1-feature_weight)*midrank(score) + feature_weight*feature
    return score
