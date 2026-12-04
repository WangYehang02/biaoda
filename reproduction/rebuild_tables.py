"""Regenerate manuscript evidence from archived score tables. No labels or GPU required."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from followup_study.stats import interval

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "study" / "results"
FOLLOWUP = ROOT / "followup_study" / "results"
NOISES = {1729, 2027, 6553}
METRIC = ["auroc", "ap"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def noise_mean(frame, keys, metrics, expected_noises=NOISES, allow_base_with_draws=False):
    """Average repeated draws within the fitted graph-seed group."""
    frame = frame.copy()
    parsed = frame.arm.str.extract(r"^(.*)-(\d+)$")
    frame["noise"] = pd.to_numeric(parsed[1])
    frame["arm"] = parsed[0].fillna(frame.arm)
    random = frame[frame.noise.notna()]
    assert random.groupby([*keys, "arm"]).noise.agg(set).map(lambda seen: seen == expected_noises).all()
    assert not random.duplicated([*keys, "arm", "noise"]).any()
    if not allow_base_with_draws:
        assert not frame[frame.noise.isna()].set_index([*keys, "arm"]).index.isin(random.set_index([*keys, "arm"]).index).any()
    return frame.groupby([*keys, "arm"])[metrics].mean()


def flow_reference():
    cols = ["var_ratio", "covariance_relative_error", "sliced_w2"]
    distributions = noise_mean(pd.read_csv(STUDY / "ref_distributions.csv"), ["dataset", "seed"], cols)
    raw = pd.read_csv(STUDY / "ref_metrics.csv").rename(columns={"auc": "auroc"})
    keys = ["dataset", "seed", "layer"]
    average = noise_mean(raw, keys, METRIC)
    p0 = pd.read_csv(FOLLOWUP / "p0_per_seed.csv")
    blocks = p0[p0.layer.isin(["q", "s", "o_adaptive", "o_fixed"])]
    p0_mean = noise_mean(blocks, keys, METRIC)
    counts = read_json(ROOT / "dataset_steps.json")
    r1_rows, p0_rows, fidelity = [], [], []
    for g, k in counts.items():
        tag = f"flow{k}"
        original = average.loc[g]
        head_scores = p0_mean.loc[g]
        for stage in ("q", "s", "o_adaptive", "o_fixed"):
            flow = head_scores.xs((stage, tag), level=("layer", "arm"))
            center = head_scores.xs((stage, "mean"), level=("layer", "arm"))
            for seed, row in (flow-center).iterrows():
                p0_rows.append(dict(dataset=g, seed=seed, stage=stage, step=k, **row.to_dict()))
            if stage != "o_fixed":
                layer = {"q": "q", "s": "raw", "o_adaptive": "score"}[stage]
                before = original.xs((layer, tag), level=("layer", "arm"))
                before_center = original.xs((layer, "mean"), level=("layer", "arm"))
                assert np.allclose(before, flow, rtol=0, atol=1e-10)
                assert np.allclose(before_center, center, rtol=0, atol=1e-10)
                for seed, row in (before-before_center).iterrows():
                    r1_rows.append(dict(dataset=g, seed=seed, stage=stage, step=k, **row.to_dict()))
        for step in (1, 5, 20):
            values = distributions.loc[g].xs(f"flow{step}", level="arm")
            score = original.xs(("score", f"flow{step}"), level=("layer", "arm"))
            for seed, row in values.join(score).iterrows():
                fidelity.append(dict(dataset=g, seed=seed, step=step, **row.to_dict()))
    r1, p0, detail = map(pd.DataFrame, (r1_rows, p0_rows, fidelity))
    r1 = r1.sort_values(["stage", "dataset", "seed"]).reset_index(drop=True)
    p0 = p0.sort_values(["stage", "dataset", "seed"]).reset_index(drop=True)
    assert np.allclose(r1[METRIC], p0[p0.stage != "o_fixed"][METRIC], rtol=0, atol=1e-10)
    grouped = detail.groupby("step")
    result = grouped[cols].median().join(grouped[METRIC].mean())
    assert len(counts)==15 and detail.groupby("step").size().eq(75).all()
    return result, detail, p0


def paired_summary(frame, row, baseline, metrics=METRIC, layers=()):
    left, right = (frame.xs(s, level="arm") for s in (row, baseline))
    result = []
    for layer in layers:
        a, b = (part.xs(layer, level="layer") for part in (left, right))
        assert a.index.equals(b.index) and a.index.is_unique
        diff = a - b
        for metric in metrics:
            wide = diff[metric].unstack("seed")
            assert wide.notna().all().all()
            result.append(dict(candidate=row, comparator=baseline, layer=layer, metric=metric,
                               graphs=len(wide), pairs=wide.size, **interval(wide.to_numpy())))
    return result


def residual_effects():
    data = pd.read_csv(STUDY / "diag_metrics.csv").rename(columns={"auc": "auroc"})
    frame = noise_mean(data, ["dataset", "seed", "layer"], METRIC, {1729, 2027})
    blocks = []
    for graph in ("books", "elliptic"):
        contrast = frame.loc[graph]
        for left, right in (("joint_full", "hidden"), ("joint_full", "joint_block"), ("joint_block", "hidden")):
            for step in (1, 20):
                for layer in ("q", "raw", "score"):
                    arms = [contrast.xs((layer, f"{name}-k{step}"), level=("layer", "arm")) for name in (left, right)]
                    assert arms[0].index.equals(arms[1].index) and len(arms[0]) == 5
                    delta = arms[0] - arms[1]
                    for metric in METRIC:
                        blocks.append(dict(dataset=graph, candidate=left, comparator=right, step=step, layer=layer, metric=metric,
                                           pairs=len(delta), mean=delta[metric].mean(), sd=delta[metric].std(ddof=1)))
    return pd.DataFrame(blocks)


def downstream():
    outcomes = []
    p2_raw = pd.read_csv(FOLLOWUP / "p2_held_out_per_seed.csv")
    p2 = noise_mean(p2_raw, ["dataset", "seed", "layer"], METRIC, allow_base_with_draws=True)
    p2_registered = read_json(FOLLOWUP / "p2_held_out_decision.json")
    p2_result = paired_summary(p2, p2_registered["complex"], p2_registered["simple"], layers=("q", "s", "geometry_fixed", "geometry_adaptive", "latent"))
    for row in p2_result:
        verify(row, p2_registered["complex_minus_simple"][row["layer"]][row["metric"]]["macro"])
        outcomes.append(dict(stage="P2", cohort="held_out", **row))
    p3_raw = pd.read_csv(FOLLOWUP / "p3_real_scores.csv").query('cohort == "holdout"')
    p3 = noise_mean(p3_raw, ["dataset", "seed", "layer"], METRIC)
    p3_registered = read_json(FOLLOWUP / "p3_real_decision.json")["real_results"]["holdout"]
    config = read_json(ROOT / "followup_study" / "p3_protocol.json")
    for comparator in config["comparators"] + ["unconditional_k20", "shuffled_inference_k20", "combined_k1"]:
        for row in paired_summary(p3, "combined_k20", comparator, layers=("q", "s", "geometry_fixed", "geometry_adaptive", "latent")):
            key = f'combined_k20_vs_{comparator}'
            verify(row, p3_registered["contrasts"][key][row["layer"]][row["metric"]]["macro"])
            outcomes.append(dict(stage="P3", cohort="holdout", **row))
    p3_dist = pd.read_csv(FOLLOWUP / "p3_real_moments.csv").query('cohort == "holdout"')
    moments = ["sliced_w2", "conditional_mean_rmse", "covariance_error", "trace_ratio"]
    grouped = noise_mean(p3_dist, ["dataset", "seed"], moments).groupby("arm")[moments].agg(["mean", "size"])
    for arm in grouped.index:
        for metric in moments:
            assert grouped.loc[arm, (metric, "size")] == 15
            assert np.isclose(grouped.loc[arm, (metric, "mean")], p3_registered["moments"][arm][metric], rtol=0, atol=1e-10)
    return pd.DataFrame(outcomes), grouped.xs("mean", axis=1, level=1)


def verify(row, registered):
    for key in ("mean", "low", "high", "sd"):
        assert np.isclose(row[key], registered[key], rtol=0, atol=1e-10), (row, registered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result, detail, p0 = flow_reference()
    decisions, p3_moments = downstream()
    files = {"finite_step.csv": result, "finite_step_per_seed.csv": detail,
             "p0_paired.csv": p0, "p0_macro.csv": p0.groupby("stage")[METRIC].mean(),
             "residual_books_elliptic.csv": residual_effects(), "p2_p3_effects.csv": decisions,
             "p3_holdout_moments.csv": p3_moments}
    for name, value in files.items():
        value.to_csv(args.output / name, index=not isinstance(value.index, pd.RangeIndex))
    print(f"Wrote {len(files)} tables and verified R1/P0 equality, P2/P3 paired intervals, and P3 fidelity.")


if __name__ == "__main__":
    main()
