"""Verify original score receipts and freeze the three-layer baseline."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stats import ROOT, interval, read_json, sha, write_json
from scoring import fixed_head

sys.path.insert(0, str(ROOT.parent / "detector"))
from evaluate import metric


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels",type=Path)
    args=p.parse_args()
    release = ROOT.parent/"detector"
    manifest = read_json(release/"bundle_manifest.json")
    study = ROOT.parent/"study"
    results_dir = study/"results"/"ref"
    dest = ROOT/"results"
    dest.mkdir(exist_ok=True)
    sources = [release/"bundle_manifest.json",*(release/"configs").glob("*.json"), *study.glob("*.py"), *(study/"results").glob("*.csv")]
    source_hashes = {str(file.relative_to(ROOT.parent)):sha(file) for file in sources}
    groups = []
    rows=[]
    max_original_error=0
    for graph, registration in manifest["graphs"].items():
        label = args.labels/f"{graph}.npy"
        assert sha(label)==registration["labels_sha256"],graph
        y = np.load(label,allow_pickle=False)
        ok=y>=0
        for seed in manifest["seeds"]:
            run = results_dir/f"{graph}_s{seed}"
            meta=read_json(run/"record.json")
            file=run/"predictions.npz"
            assert sha(file)==meta["predictions_sha256"]
            assert not meta["labels_read"] and len(y)==registration["nodes"]
            assert meta["dataset"]==graph and meta["seed"]==seed
            anchor=f'flow{meta["published_steps"]}-1729'
            head=meta["heads"][anchor]
            groups.append(dict(graph=graph,record_sha256=sha(run/"record.json"),**meta))
            with np.load(file,allow_pickle=False) as scores:
                geometry=[scores[key+"/score"] for key in ("geometry_reference","geometry_degree_rank","geometry_feature_anchor")]
                orig=fixed_head(scores[anchor+"/raw"],*geometry,head)
                err=float(np.max(np.abs(orig-scores[anchor+"/score"])))
                max_original_error=max(max_original_error,err)
                assert err<5e-12,(graph,seed,err)
                for arm in meta["heads"]:
                    q,s,o=[scores[f"{arm}/{layer}"] for layer in ("q","raw","score")]
                    frozen=fixed_head(s,*geometry,head)
                    for layer,score in (("q",q),("s",s),("o_adaptive",o),("o_fixed",frozen)):
                        auc,ap=metric(y[ok],score[ok])
                        record=dict(dataset=graph,seed=seed,arm=arm,layer=layer,auroc=auc,ap=ap)
                        rows.append(record)
                for layer in ("raw","score"):
                    auc,ap=metric(y[ok],scores[f"archived/{layer}"][ok])
                    rows.append(dict(dataset=graph,seed=seed,arm="archived",layer=layer,auroc=auc,ap=ap))
    df=pd.DataFrame(rows)
    df.to_csv(dest/"p0_per_seed.csv",index=False)
    delta=[]
    for (graph,layer),frame in df.groupby(["dataset","layer"]):
        base=frame[frame.arm=="mean"].set_index("seed")
        if base.empty:
            continue
        for arm,part in frame.groupby("arm"):
            part=part.set_index("seed")
            for name in ("auroc","ap"):
                delta.append(dict(dataset=graph,layer=layer,arm=arm,metric=name,
                                  **interval((part[name]-base[name]).to_numpy())))
    pd.DataFrame(delta).to_csv(dest/"p0_intervals.csv",index=False)
    receipt=dict(status="pass", release_commit=read_json(ROOT/"protocol.json")["release_commit"],
                 protocol_sha256=sha(ROOT/"protocol.json"), source_hashes=source_hashes,
                 reconstructed_head_max_error=max_original_error, groups=groups)
    write_json(dest/"p0_receipt.json",receipt)
    print(f'{len(groups)} verified graph-seed packs, {len(df)} scores, frozen-head max error {max_original_error}')


if __name__=="__main__":
    main()
