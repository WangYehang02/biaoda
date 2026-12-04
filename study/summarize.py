"""Produce paired graph-level summaries and the data embedded in the research canvas."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


P = Path(__file__).resolve().parent / "results"


def read(name):
    return pd.read_csv(P / f"{name}.csv")


def rounded(frame):
    return json.loads(frame.round(6).to_json(orient="index"))


def deltas(a, b):
    return a[["auc", "ap"]] - b[["auc", "ap"]]


def matched_metrics(mode, split=False):
    data = read(f"{mode}_metrics")
    if split:
        data["arm"] = data.arm.str.replace(r"-\d+$", "", regex=True)
    return data.groupby(["dataset", "seed", "arm", "layer"])[["auc", "ap"]].mean()


def arm(data, name, layer):
    return data.xs((name, layer), level=("arm", "layer"))


def reference_summary():
    ref = matched_metrics("ref", split=True)
    archive = arm(ref, "archived", "score")
    steps = {"amazon", "amazon_all"}
    scores = ["ae", "mean", "gaussian", "permute", "flow1", "flow5", "flow20",
              "geometry_reference", "geometry_feature_anchor", "geometry_degree_rank", "archived"]
    available = set(ref.droplevel(["dataset", "seed"]).index)
    abs_metrics = {layer: {name: rounded(arm(ref, name, layer).groupby("dataset").mean())
                           for name in scores if (name, layer) in available}
                   for layer in ("q", "raw", "score")}
    distribution = read("ref_distributions")
    distribution["arm"] = distribution.arm.str.split("-").str[0]
    distribution = distribution.groupby(["dataset", "seed", "arm"]).mean(numeric_only=True)
    stats = {name: rounded(distribution.xs(name, level="arm").groupby("dataset").mean())
             for name in distribution.index.get_level_values("arm").unique()}
    one = ~archive.index.get_level_values("dataset").isin(steps)
    published = pd.concat([arm(ref, "flow1", "score")[one], arm(ref, "flow5", "score")[~one]]).sort_index()
    paired = deltas(published, arm(ref, "mean", "score"))
    by_graph = paired.groupby("dataset").mean()
    sign_counts = {"abs_auc_gt_1": int((by_graph.auc.abs() > 1).sum()),
                   "abs_ap_gt_1": int((by_graph.ap.abs() > 1).sum()),
                   "auc_positives": int((by_graph.auc > 0).sum()),
                   "ap_positives": int((by_graph.ap > 0).sum())}
    parity = read("ref_parity")
    ranks = read("ref_ranks")
    def rank_mean(arm_name, compare):
        block = ranks[(ranks.arm == arm_name) & (ranks["compare"] == compare)]
        return rounded(block.groupby("layer")[["spearman"]].median())
    final_by_graph = rounded(by_graph)
    summary = dict(metrics=abs_metrics, distribution=stats, final_release_vs_mean=final_by_graph,
                   signs=sign_counts,
                   parity=rounded(parity.groupby("layer")[["relative_rms", "spearman"]]
                                  .agg({"relative_rms": "max", "spearman": "min"})),
                   flow1_vs_mean_rank=rank_mean("flow1", "mean"),
                   flow1_seed_rank=rank_mean("flow1", "flow1-2027"),
                   flow20_seed_rank=rank_mean("flow20", "flow20-2027"))
    print("REFERENCE release K, inference seeds averaged, vs target mean")
    print(by_graph.round(3).to_string())
    print("Macro (auc, ap)", by_graph.mean().round(3).to_dict(), sign_counts)
    print("Archived minus target centroid, paired macro", deltas(archive, arm(ref, "mean", "score"))
          .mean().round(3).to_dict())
    for layer in ("q", "raw", "score"):
        print("Absolute macro", layer, {name: arm(ref, name, layer).mean().round(3).to_dict()
                                         for name in abs_metrics[layer]})
    print("Median latent distribution", {name: distribution.xs(name, level="arm").median().round(3).to_dict()
                                         for name in ("flow1", "flow5", "flow20", "mean", "gaussian", "permute")})
    print("Parity", summary["parity"], "Ranks", summary["flow1_vs_mean_rank"],
          summary["flow1_seed_rank"], summary["flow20_seed_rank"])
    return summary


def diag_summary():
    diag = matched_metrics("diag", split=True)
    train = read("diag_training")
    grad = read("diag_gradients")
    steps = {"amazon"}
    comparisons = [("joint_block", "hidden"), ("joint_full", "joint_block"),
                   ("joint_full", "hidden"), ("joint_full", "joint_permute"),
                   ("hidden_input_aux", "hidden")]
    contrasts = {}
    for left, right in comparisons:
        key = f"{left}_minus_{right}"
        contrasts[key] = {}
        for k in (1, 5, 20):
            k1, k2 = f"{left}-k{k}", f"{right}-k{k}"
            if k1 not in diag.index.get_level_values("arm"):
                continue
            contrasts[key][str(k)] = {}
            for layer in ("q", "raw", "score"):
                differences = deltas(arm(diag, k1, layer), arm(diag, k2, layer))
                contrasts[key][str(k)][layer] = rounded(differences.groupby("dataset").mean())
        val = train.pivot(index=["dataset", "seed", "t"], columns="arm", values="hidden_mse")
        m = (val[left] - val[right]).groupby(["dataset", "t"]).mean().unstack()
        contrasts[key]["mse"] = rounded(m)
        print(key, "H MSE differences")
        print(m.round(4).to_string())
        release = []
        for k, layers in contrasts[key].items():
            if k == "mse" or k == "20":
                continue
            release.extend((g, d["auc"], d["ap"]) for g, d in layers["score"].items()
                           if (int(k) == 5) == (g in steps))
        print("release steps, final metrics", release)
        print("K20 final metrics", contrasts[key]["20"]["score"])
    dist = read("diag_distributions")
    noise = dist[dist.noise_r_effect.notna()].copy()
    noise["arm"] = noise.arm.str.split("-").str[0]
    print("Endpoint residual base noise sensitivity")
    print(noise.groupby(["dataset", "arm"]).noise_r_effect.mean().unstack().round(4))
    conflicts = grad[(grad.step != 0) & (grad.t == "uniform")].copy()
    conflicts["negative"] = conflicts.cosine < 0
    conflicts = conflicts.groupby("dataset")[["negative", "cosine", "relative_aux_norm"]].mean()
    print("Gradient uniform t during training")
    print(conflicts.round(3))
    return dict(contrasts=contrasts, gradient=rounded(conflicts),
                noise=rounded(noise.groupby(["dataset", "arm"]).noise_r_effect.mean().unstack()))


def moments_summary():
    data = matched_metrics("moments")
    names = ("flow", "flow_center", "centered_flow", "flow_diag_gaussian", "flow_cov_gaussian")
    contrasts = {}
    for name in names:
        contrasts[name] = {}
        for layer in ("q", "raw", "score"):
            delta = deltas(arm(data, name, layer), arm(data, "target_center", layer))
            contrasts[name][layer] = rounded(delta.groupby("dataset").mean())
    for name in names:
        print(name, "score delta vs target centroid")
        print(pd.DataFrame(contrasts[name]["score"]).T.round(3).to_string())
    return contrasts


def main():
    summary = dict(reference=reference_summary(), residual=diag_summary())
    if (P / "moments_metrics.csv").exists():
        summary["moments"] = moments_summary()
    (P / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
