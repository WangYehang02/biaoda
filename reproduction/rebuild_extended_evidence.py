"""Rebuild selected manuscript and mechanism tables from released aggregate metrics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from followup_study.stats import interval


ROOT = Path(__file__).resolve().parent
FOLLOWUP = ROOT / "followup_study" / "results"
EXTENDED = ROOT / "extended_evidence"
KEYS = ["dataset", "seed"]
GRAPH_ORDER = ["books", "elliptic", "cora", "reddit", "amazon", "facebook"]
REGISTERED_SEEDS = [0, 1, 2]


def p1_table():
    formal = pd.read_csv(FOLLOWUP / "synthetic_formal.csv")
    defaults = {"pi": .08, "minority": .30, "beta": .10, "delta": 3., "sigma": 1., "eta": .10}
    formal = formal[(formal[list(defaults)] == pd.Series(defaults)).all(axis=1)]
    confirm = pd.read_csv(FOLLOWUP / "synthetic_confirmation.csv")
    registered = json.loads((FOLLOWUP / "p1_synthetic_gate.json").read_text(encoding="utf-8"))
    rows = []
    for stage, frame, arm, count in [("formal", formal, "community", 10), ("confirmation", confirm, "neighbor", 20)]:
        for mechanism, group in frame.groupby("mechanism"):
            for metric, entry in [("context_mismatch_auroc", "mismatch_delta"), ("rare_fpr", "rare_fpr_delta")]:
                pair = group.pivot(index="graph_seed", columns="arm", values=metric)
                assert len(pair) == count
                statistics = interval((pair[arm] - pair["global"]).to_numpy())
                expected = registered[stage]["details"][mechanism][entry]
                for key in statistics:
                    np.testing.assert_allclose(statistics[key], expected[key], atol=1e-10, rtol=0)
                rows.append({"stage": stage, "mechanism": mechanism, "candidate": arm, "baseline": "global",
                             "metric": metric, "graph_instances": count, "candidate_percent": pair[arm].mean(),
                             "baseline_percent": pair["global"].mean(), "unit": "percentage_points",
                             "registered_stage_decision": registered[stage]["decision"], **statistics})
    return pd.DataFrame(rows)


def p3_pollution():
    metrics = ["mismatch_auroc", "rare_fpr"]
    frame = pd.concat([pd.read_csv(FOLLOWUP / f"p3_synthetic_{mechanism}.csv")
                       for mechanism in ("sbm", "degree_corrected")], ignore_index=True)
    flow = frame[(frame.arm == "combined") & (frame.steps == 20)]
    base = frame[(frame.arm == "neighbor1") & (frame.steps == 0)]
    grouping = ["mechanism", "eta", "beta", "graph_seed"]
    assert (flow.groupby(grouping).noise.agg(set) == {1729, 2027, 6553}).all()
    assert not flow.duplicated(grouping + ["noise"]).any()
    left = flow.groupby(grouping)[metrics].mean()
    right = base.set_index(grouping)[metrics].sort_index()
    assert left.index.equals(right.index) and right.index.is_unique
    registered = pd.read_csv(FOLLOWUP / "p3_pollution_intervals.csv")
    registered = registered[(registered.step == 20) & (registered.baseline == "neighbor1")].set_index(grouping[:-1] + ["metric"])
    rows = []
    for values, part in (left - right).groupby(level=grouping[:-1]):
        for metric in metrics:
            assert len(part) == 10
            stats = interval(part[metric].to_numpy())
            expected = registered.loc[(*values, metric)]
            np.testing.assert_allclose(list(stats.values()), [expected[k] for k in stats], atol=1e-10, rtol=0)
            rows.append(dict(zip(grouping[:-1], values), metric=metric, graph_instances=len(part),
                             left="combined_k20", right="neighbor1", unit="percentage_points", **stats))
    result = pd.DataFrame(rows)
    rare = -result[result.metric.eq("rare_fpr")]["mean"]
    assert len(rare) == 10 and (round(rare.min(), 2), round(rare.max(), 2)) == (9.35, 30.58)
    return result


def a1_spectra_and_errors():
    spectra = pd.read_csv(EXTENDED / "a1_gaussian_spectra.csv")
    spectra = spectra.groupby(["steps", "eigenvalue"])[["oracle", "mlp"]].median().reset_index()
    blocks = []
    for table, source in [("a1_gaussian_errors.csv", "Gaussian target"), ("a1_frozen_error.csv", "Graph target")]:
        errors = pd.read_csv(EXTENDED / table)
        values = ["total_fro", "discrete_fro", "field_fro", "cross_fro_squared"]
        np.testing.assert_allclose(errors.total_fro**2, errors.discrete_fro**2 + errors.field_fro**2 + errors.cross_fro_squared,
                                   atol=1e-12, rtol=0)
        blocks.append(errors.groupby("steps")[values].median().reset_index().assign(source=source))
    return spectra, pd.concat(blocks, ignore_index=True)


def a2_certificates():
    basic = pd.read_csv(EXTENDED / "a2_pair_certificates.csv")
    tighter = pd.read_csv(EXTENDED / "a2_tie_aware_certificate.csv")
    assert len(basic) == 756 and len(tighter) == 252
    assert (basic.actual_pair_change <= basic.certified_bound + 1e-10).all()
    joint = basic[basic.layer.eq("o")].merge(tighter, on=KEYS + ["case", "mode"], suffixes=("_basic", "_tight"), validate="one_to_one")
    assert len(joint) == 252 and (joint.actual_pair_change <= joint.certified_pair_bound + 1e-10).all()
    grouped = joint.groupby(["case", "mode"])
    assert grouped.size().eq(18).all()
    return grouped.agg(flip_stable_basic=("flip_stable_basic", "sum"), flip_stable_tight=("flip_stable_tight", "sum"),
                       median_basic_pair_fraction=("certified_bound", "median"),
                       median_tight_pair_fraction=("certified_pair_bound", "median"),
                       median_observed_pair_fraction=("actual_pair_change", "median")).reset_index()


def aligned_metric(frame, metric, left, right):
    values = frame.pivot(index=KEYS, columns="arm", values=metric)
    assert len(values) == 18 and values[[left, right]].notna().all().all()
    return values[left], values[right]


def optimization_metrics():
    h = "hidden"
    dup = "duplicate_h"
    control = "duplicate_joint_control"
    projected = "duplicate_endpoint_projected_aux"
    mse = pd.read_csv(EXTENDED / "r01_velocity.csv").query("t == 'uniform'")
    r01_detect = pd.read_csv(EXTENDED / "r01_scores.csv").query("layer == 'score' and stratum == 'all' and steps == published_steps")
    r08_endpoint = pd.read_csv(EXTENDED / "r08_endpoint.csv")
    r08_detect = pd.read_csv(EXTENDED / "r08_scores.csv").query("layer == 'score' and stratum == 'all' and step_role == 'published'")
    rows = []
    comparisons = [("R01", mse, "hidden_mse", dup, h, "coordinate_MSE"),
                   ("R01", r01_detect, "ap", dup, h, "percentage_points"),
                   ("R08", r08_endpoint, "g0", projected, control, "coordinate_MSE"),
                   ("R08", r08_detect, "ap", projected, control, "percentage_points")]
    for study, frame, metric, left, right, unit in comparisons:
        a, b = aligned_metric(frame, metric, left, right)
        rows.append({"study": study, "metric": metric, "left": left, "right": right, "unit": unit,
                     "left_macro": a.mean(), "right_macro": b.mean(), "delta": (a - b).mean(),
                     "relative_reduction_percent": 100 * (1 - a.mean() / b.mean()) if unit == "coordinate_MSE" else None})
    result = pd.DataFrame(rows)
    np.testing.assert_allclose(result.delta.to_numpy(), [-0.061313, -.210, -.012005745, .001496], atol=5e-4, rtol=0)
    return result


def factorial(frame):
    lower, upper = frame["000"], frame["111"]
    raw = ((frame["100"] - lower) + (upper - frame["011"])) / 2
    degree = ((frame["010"] - lower) + (frame["011"] - frame["001"]) +
              (frame["110"] - frame["100"]) + (upper - frame["101"])) / 4
    feature = ((frame["001"] - lower) + (frame["011"] - frame["010"]) +
               (frame["101"] - frame["100"]) + (upper - frame["110"])) / 4
    out = pd.DataFrame(dict(total=upper - lower, grouped_raw=raw, degree=degree, feature=feature, grouped_head=degree + feature))
    np.testing.assert_allclose(out.total, out.grouped_raw + out.grouped_head, atol=1e-10, rtol=0)
    return out


def r11_attribution():
    raw = pd.read_csv(EXTENDED / "r11_cells.csv")
    keys = ["dataset", "seed", "replicate", "candidate", "metric"]
    cells = [f"{i:03b}" for i in range(8)]
    assert len(raw) == 432 and not raw.duplicated(keys).any()
    assert set(raw.dataset) == set(GRAPH_ORDER) and set(raw.seed) == set(REGISTERED_SEEDS)
    assert raw.groupby(["dataset", "candidate", "metric"]).size().eq(12).all()
    assert raw.groupby(["dataset", "seed", "candidate", "metric"]).replicate.agg(set).map(lambda s: s == {0, 1, 2, 3}).all()
    by_seed = raw.groupby(["dataset", "seed", "candidate", "metric"])[cells].mean()
    by_graph = by_seed.groupby(level=["dataset", "candidate", "metric"]).mean()
    macro = by_graph.groupby(level=["candidate", "metric"]).mean()
    report = factorial(macro)
    expected = json.loads((EXTENDED / "r11_expected_macro.json").read_text(encoding="utf-8"))
    for record in expected:
        key = (record["candidate"], record["metric"])
        stats = ["total", "grouped_raw", "degree", "feature", "grouped_head"]
        np.testing.assert_allclose(report.loc[key, stats], [record[k] for k in stats], atol=1e-10, rtol=0)
    report = report.reset_index().assign(dataset="macro")
    result = pd.concat([factorial(by_graph).reset_index(), report], ignore_index=True)
    result["unit"] = result.metric.map({"ap": "percentage_points", "auroc": "percentage_points", "fixed_opposite_pair_credit": "fraction_difference"})
    assert result.unit.notna().all()
    return result


def plot_p3_fidelity(tables, figures):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    arms = {"combined_k1": "Conditional\n1 step", "combined_k5": "Conditional\n5 steps",
            "combined_k20": "Conditional\n20 steps", "unconditional_k20": "Unconditional\n20 steps",
            "shuffled_inference_k20": "Shuffled\ncontext", "mlp_combined": "Conditional\nMLP"}
    source = pd.read_csv(tables / "p3_holdout_moments.csv").set_index("arm")
    data = source.loc[list(arms), "sliced_w2"]
    np.testing.assert_allclose(data.round(3), [.324, .133, .142, .695, .725, .110], atol=1e-12, rtol=0)
    figures.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.4, 3.25), layout="constrained")
    ax.bar(list(arms.values()), data, color=["#277481"] * 3 + ["#747e8a"] * 2 + ["#9e6829"], width=.65)
    for x, value in enumerate(data):
        ax.text(x, value + .017, f"{value:.3f}", ha="center", fontsize=9)
    ax.set(ylim=(0, .82), ylabel="Groupwise sliced Wasserstein distance", title="Conditional reference fidelity on historical P3 holdouts")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures / "p3_groupwise_fidelity.pdf", metadata={"Creator": "Matplotlib", "CreationDate": None})
    fig.savefig(figures / "p3_groupwise_fidelity.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-tables", type=Path, default=None)
    parser.add_argument("--figures", type=Path, default=None)
    args = parser.parse_args()
    if (args.base_tables is None) != (args.figures is None):
        parser.error("--base-tables and --figures must be supplied together")
    args.output.mkdir(parents=True, exist_ok=True)
    spectra, errors = a1_spectra_and_errors()
    tables = {"p1_gate_and_confirmation.csv": p1_table(), "p3_pollution_k20_neighbor.csv": p3_pollution(),
              "a1_gaussian_spectral_medians.csv": spectra, "a1_covariance_error_medians.csv": errors,
              "a2_certificate_medians.csv": a2_certificates(), "residual_mechanism_selected.csv": optimization_metrics(),
              "r11_grouped_attribution.csv": r11_attribution()}
    for name, table in tables.items():
        table.to_csv(args.output / name, index=False)
    if args.figures is not None:
        plot_p3_fidelity(args.base_tables, args.figures)
    print(f"Rebuilt {len(tables)} additional tables from existing metrics.")


if __name__ == "__main__":
    main()
