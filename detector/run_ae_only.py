"""Research candidate: frozen graph AE plus the published geometry score head.

This entry point uses neither the unconditional flow nor residual/prototype
conditioning. It does not replace the locked FMGAD-H release entry point.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(os.environ.get("BET_DOWN_ROOT", Path(__file__).resolve().parent)).resolve()
sys.path.insert(0, str(ROOT))
import run as release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("seed", type=int)
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--geometry-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--wall-seconds", type=int, default=2400)
    args = parser.parse_args()
    if args.wall_seconds <= 0 or (not args.check_only and args.output is None):
        parser.error("Positive --wall-seconds and --output are required for training")
    started = time.monotonic()
    deadline = time.time() + args.wall_seconds
    manifest_path = ROOT / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.dataset not in manifest["datasets"] or args.seed not in manifest["seeds"]:
        parser.error("Dataset and seed must lie in the registered release grid")
    info = manifest["graphs"][args.dataset]
    for relative, digest in manifest["files"].items():
        release.checked_file(ROOT, relative, digest)
    config_path = ROOT / f"configs/{args.dataset}.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg["dataset"] != args.dataset or cfg["graph"]["input_sha256"] != info["input_sha256"]:
        raise ValueError("Config and registered input disagree")
    graph_file = release.bundle_member(args.inputs, f"{args.dataset}.npz")
    x, edge, input_file_sha, input_verification = release.verify_input(graph_file, info)
    geometry_cache = release.load_geometry(args.geometry_dir, args.dataset, info) if args.geometry_dir else None
    if args.check_only:
        print(f"Validated AE-only {args.dataset} seed {args.seed}: {len(x)} nodes, "
              f"{edge.shape[1]} edge entries ({input_verification})")
        return

    os.environ["FMGAD_REUSE_CHECKPOINTS"] = "0"
    sys.path[:0] = [str(ROOT / "method"), str(ROOT / "followup")]
    import numpy as np
    import torch
    import torch_geometric
    from ae_reconstruction import state_sha
    from train_free_aux import array_record

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA-capable PyTorch environment")
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = release.construct(args.seed, cfg, x, edge, geometry_cache,
                                ROOT / "backbone", args.output, deadline)
    del x, edge
    model, graph = runtime["model"], runtime["graph"]
    ae_sha = state_sha(model.ae)
    if ae_sha != runtime["ae_record"]["selected_state_sha256"]:
        raise ValueError("Selected AE checkpoint changed")
    with torch.no_grad():
        latent = model.ae.encode(graph.x, graph.edge_index)
        q = runtime["decode"](latent)
        raw = runtime["smooth"](q, graph.edge_index,
                                cfg["inference"]["score_smoothing_alpha"], q.device).cpu().numpy()
    score, head = runtime["geometry_score"](raw, runtime["geometry"])
    if (q.shape != (info["nodes"],) or raw.shape != (info["nodes"],) or
            score.shape != (info["nodes"],)
            or not torch.isfinite(q).all() or not np.isfinite(raw).all() or
            not np.isfinite(score).all()):
        raise ValueError("Invalid AE-only score")
    if time.time() >= deadline:
        raise TimeoutError("AE-only fit or scoring exceeded the deadline")
    score_path = args.output / "scores.npz"
    geometry = runtime["geometry"]
    np.savez_compressed(score_path, score=score, raw=raw, q=q.cpu().numpy(),
                        geometry_reference=geometry.reference,
                        geometry_feature_anchor=geometry.feature_anchor,
                        geometry_degree=geometry.degree,
                        geometry_degree_rank=geometry.degree_rank)
    environment = dict(python=platform.python_version(), numpy=np.__version__,
                       torch=torch.__version__, torch_geometric=torch_geometric.__version__,
                       cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), host=platform.node())
    receipt = dict(status="complete", candidate="ae_only_geometry_head", dataset=args.dataset,
                   seed=args.seed, input_sha256=info["input_sha256"],
                   input_file_sha256=input_file_sha, input_verification=input_verification,
                   nodes=info["nodes"], config_sha256=release.file_sha256(config_path),
                   bundle_manifest_sha256=release.file_sha256(manifest_path),
                   candidate_code_sha256=release.file_sha256(Path(__file__)),
                   labels_read=False, new_ae_fits=1, new_flow_fits=0,
                   new_conditional_fits=0, ae_state_sha256=ae_sha,
                   ae_record_sha256=release.file_sha256(args.output / "ae_record.json"),
                   ae_checkpoint_sha256=runtime["ae_record"]["selected_checkpoint_sha256"],
                   scoring=dict(geometry_diagnostics=head,
                                smoothing_alpha=cfg["inference"]["score_smoothing_alpha"]),
                   environment=environment, backend=cfg["runtime"]["backend"],
                   scores_sha256=release.file_sha256(score_path), array=array_record(score),
                   elapsed_seconds=time.monotonic() - started,
                   geometry_source="recomputed_from_graph" if geometry_cache is None else "frozen_external",
                   geometry_sha256=None if geometry_cache is None else info["geometry"]["geometry_sha256"])
    with (args.output / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(f"Complete AE-only {args.dataset} seed {args.seed} after "
          f"{receipt['elapsed_seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
