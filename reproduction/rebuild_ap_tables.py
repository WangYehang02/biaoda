"""Rebuild AP intervals from unordered precision-fraction counts on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "ap_evidence"
KEYS = ["dataset", "seed", "case", "mode", "variant"]
TERMS = {"baseline": "baseline_ap_percent", "observed": "observed_ap_percent",
         "lower": "lower_ap_percent", "upper": "upper_ap_percent"}
COUNT_COLUMNS = ["precision_numerator", "precision_denominator", "frequency"]


def rebuild():
    facts = pd.read_csv(EVIDENCE / "ap_archived_per_checkpoint.csv").set_index(KEYS).sort_index()
    protocol = json.loads((EVIDENCE / "ap_evaluation_protocol.json").read_text(encoding="utf-8"))
    counts = pd.read_csv(EVIDENCE / "ap_precision_histograms.csv.gz")
    assert list(counts) == [*KEYS, "term", *COUNT_COLUMNS]
    assert all(pd.api.types.is_integer_dtype(counts[column]) for column in COUNT_COLUMNS)
    assert (counts[COUNT_COLUMNS] > 0).all().all()
    assert (counts.precision_numerator <= counts.precision_denominator).all()
    assert not counts.duplicated([*KEYS, "term", *COUNT_COLUMNS[:2]]).any()
    assert set(counts.term) == set(TERMS)
    assert len(facts) == protocol["expected_rows"] == 504 and facts.index.is_unique

    metadata = facts[["eligible", "positives", "flip_stable"]].reset_index()
    counts = counts.merge(metadata, on=KEYS, how="left", validate="many_to_one")
    assert counts.eligible.notna().all()
    assert (counts.precision_denominator <= counts.eligible).all()
    assert (counts.precision_numerator <= counts.positives).all()
    counts["weighted_precision"] = counts.frequency * counts.precision_numerator / counts.precision_denominator
    group = counts.groupby([*KEYS, "term"], sort=True)
    total = group.frequency.sum().unstack("term")
    sums = group.weighted_precision.sum().unstack("term")
    assert total.index.equals(facts.index)
    assert total.notna().all().all() and total.eq(facts.positives, axis="index").all().all()

    result = (100 * sums / total).rename(columns=TERMS).join(facts[["eligible", "positives", "flip_stable"]])
    result["observed_ap_change_pp"] = result.observed_ap_percent - result.baseline_ap_percent
    result["abs_observed_ap_change_pp"] = result.observed_ap_change_pp.abs()
    result["ap_interval_width_pp"] = result.upper_ap_percent - result.lower_ap_percent
    result["max_abs_ap_change_cap_pp"] = np.maximum(result.upper_ap_percent - result.baseline_ap_percent,
                                                      result.baseline_ap_percent - result.lower_ap_percent)
    measures = [*TERMS.values(), "observed_ap_change_pp", "abs_observed_ap_change_pp",
                "ap_interval_width_pp", "max_abs_ap_change_cap_pp"]
    np.testing.assert_allclose(result[measures], facts[measures], atol=1e-9, rtol=0)
    assert (result.lower_ap_percent <= result.observed_ap_percent + 1e-9).all()
    assert (result.upper_ap_percent >= result.observed_ap_percent - 1e-9).all()

    levels = ["case", "mode", "variant"]
    grouped = result.groupby(level=levels)
    assert grouped.size().eq(18).all()
    summary = grouped.agg(median_abs_change_pp=("abs_observed_ap_change_pp", "median"),
                          median_upper_abs_change_pp=("max_abs_ap_change_cap_pp", "median"),
                          median_interval_width_pp=("ap_interval_width_pp", "median"),
                          stable_flip_groups=("flip_stable", "sum"),
                          groups_width_over_50_pp=("ap_interval_width_pp", lambda width: int((width > 50).sum())))
    archived = json.loads((EVIDENCE / "ap_archived_summary.json").read_text(encoding="utf-8"))
    reference = pd.DataFrame(archived["summary"]).set_index(levels).sort_index()
    assert summary.index.equals(reference.index)
    np.testing.assert_allclose(summary[reference.columns], reference, atol=1e-9, rtol=0)

    # Pair within the same graph, fitted checkpoint, perturbation, and mode.
    # The median of the paired reductions need not be the difference of medians.
    pair_width = result.ap_interval_width_pp.unstack("variant")
    paired_drop = pair_width.stored_basic - pair_width.tie_aware_replay
    paired = paired_drop.groupby(level=["case", "mode"]).agg(
        paired_groups_strictly_tighter=lambda d: int((d > 1e-9).sum()),
        median_paired_width_reduction_pp="median",
    )
    target = paired.loc[("interpolate-0.01", "decoder")]
    assert target.paired_groups_strictly_tighter == 6
    assert abs(target.median_paired_width_reduction_pp) < 1e-9
    summary = summary.join(paired, on=["case", "mode"], validate="many_to_one")
    return result.reset_index(), summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    rows, summary = rebuild()
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "ap_by_checkpoint.csv", index=False)
    summary.to_csv(out / "ap_by_perturbation.csv", index=False)
    print(f"Reconstructed {len(rows)} AP intervals and {len(summary)} summary rows from aggregate precision counts.")


if __name__ == "__main__":
    main()
