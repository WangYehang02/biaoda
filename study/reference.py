"""Rescore frozen FMGAD-H checkpoints and matched latent references, without labels."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(os.environ.get("DETECTOR_ROOT", Path(__file__).resolve().parents[1] / "detector"))
sys.path[:0] = [str(ROOT), str(ROOT / "method"), str(ROOT / "followup")]
import run as release
import ae_reconstruction
from fixed_group import prepare_fixed_coordinates


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


release.file_sha256 = sha256


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def setup(args):
    manifest = read_json(ROOT / "bundle_manifest.json")
    for path, digest in manifest["files"].items():
        release.checked_file(ROOT, path, digest)
    cfg = read_json(ROOT / "configs" / f"{args.dataset}.json")
    record = manifest["graphs"][args.dataset]
    x, edge, input_sha, verified = release.verify_input(args.inputs / f"{args.dataset}.npz", record)
    receipt = read_json(args.checkpoint / "receipt.json")
    assert (receipt["dataset"], receipt["seed"]) == (args.dataset, args.seed)
    assert receipt["status"] == "complete" and receipt["labels_read"] is False
    fit = args.checkpoint / "fit" / "dm_self.pt"
    assert release.file_sha256(fit) == receipt["checkpoint_sha256"]
    if args.historical_ae:
        expected = receipt["fixed_group"]["parent_selected_ae_sha256"]
        candidates = args.historical_ae.glob("*.pt")
        ae = next(path for path in candidates if release.file_sha256(path) == expected)
    else:
        ae_record = read_json(args.checkpoint / "ae_record.json")
        ae = args.checkpoint / "ae_checkpoints" / (str(ae_record["selected_epoch"]) + ".pt")
        assert release.file_sha256(ae) == receipt["ae_checkpoint_sha256"]

    def load_frozen(model, graph, output, **_):
        state = torch.load(ae, map_location="cpu", weights_only=True)["state_dict"]
        model.ae.load_state_dict(state, strict=True)
        actual = ae_reconstruction.state_sha(model.ae)
        assert actual == receipt["ae_state_sha256"], (actual, receipt["ae_state_sha256"])
        return dict(selected_state_sha256=actual)

    geometry = None
    if args.geometry and record.get("geometry"):
        geometry = release.load_geometry(args.geometry, args.dataset, record)
    old_fit = ae_reconstruction.train_new_ae
    try:
        ae_reconstruction.train_new_ae = load_frozen
        runtime = release.construct(args.seed, cfg, x, edge, geometry, ROOT / "backbone",
                                    args.output, time.time() + 3600)
    finally:
        ae_reconstruction.train_new_ae = old_fit
    with torch.no_grad():
        targets, h, mean, scale = prepare_fixed_coordinates(runtime)
    width = h.shape[1]
    model = runtime["FlowMatchingModel"](runtime["MLPFlowMatching"](width), width).cuda()
    model.load_state_dict(torch.load(fit, map_location="cpu", weights_only=True)["state_dict"])
    assert ae_reconstruction.state_sha(model) == receipt["final_state_sha256"]
    model.eval()
    source = dict(dataset=args.dataset, seed=args.seed, input_sha256=input_sha, verification=verified,
                  ae_sha256=receipt["ae_state_sha256"], flow_sha256=receipt["final_state_sha256"],
                  checkpoint_source=str(args.checkpoint), geometry="frozen" if geometry else "recomputed",
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, labels_read=False)
    return runtime, targets, h, mean, scale, model.velocity_fn, source


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("seed", type=int)
    for arg in ("inputs", "checkpoint", "output"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--geometry", type=Path)
    p.add_argument("--historical-ae", type=Path)
    return p


def generator(seed, tensor):
    return torch.Generator(device=tensor.device).manual_seed(seed)


def noise_for(z, seed):
    return torch.randn(z.shape, dtype=z.dtype, device=z.device, generator=generator(seed, z))


def sample(runtime, field, e, steps):
    sampler = runtime["detector"].sample_flow_matching
    return torch.cat([sampler(field, block, num_steps=steps) for block in e.split(8192)])


class Readout:
    def __init__(self, runtime):
        self.runtime = runtime
        self.arrays = {}
        self.heads = {}

    @torch.no_grad()
    def add(self, name, latent):
        r = self.runtime
        q = r["decode"](latent.contiguous())
        raw = r["smooth"](q, r["graph"].edge_index, r["cfg"]["inference"]["score_smoothing_alpha"],
                          q.device)
        q, raw = q.cpu().numpy(), raw.cpu().numpy()
        score, head = r["geometry_score"](raw, r["geometry"])
        assert all(np.isfinite(a).all() for a in (q, raw, score)), name
        for layer, values in (("q", q), ("raw", raw), ("score", score)):
            self.arrays[f"{name}/{layer}"] = values
        self.heads[name] = head


class Distribution:
    def __init__(self, target):
        self.target_mean = target.mean(0)
        centered = target - self.target_mean
        self.trace = centered.square().mean().item()
        self.cov = (centered.T @ centered) / len(target)
        self.indices = torch.randperm(len(target), generator=generator(571, target),
                                      device=target.device)[:8192]
        width = target.shape[1]
        directions = noise_for(target.new_empty((width, 32)), 6601)
        self.directions = directions / torch.linalg.vector_norm(directions, dim=0)
        self.projected = self.sorted_projections(target)

    def sorted_projections(self, values):
        return torch.sort(values[self.indices] @ self.directions, dim=0).values

    def summary(self, values):
        center = values.mean(0)
        centered = values - center
        cov = (centered.T @ centered) / len(values)
        bias = (center - self.target_mean).square().mean().item() / self.trace
        spread = centered.square().mean().item() / self.trace
        return dict(var_ratio=spread, mean_bias_rmse=math.sqrt(bias),
                    rms_to_target_mean=math.sqrt(spread + bias),
                    covariance_relative_error=(torch.linalg.norm(cov - self.cov)
                                               / torch.linalg.norm(self.cov)).item(),
                    sliced_w2=(self.sorted_projections(values) - self.projected).square().mean().sqrt().item())


def write_result(output, reader, metadata):
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "predictions.npz", **reader.arrays)
    metadata.update(heads=reader.heads, predictions_sha256=release.file_sha256(output / "predictions.npz"),
                    peak_cuda_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2))
    (output / "record.json").write_text(json.dumps(metadata, allow_nan=False), encoding="utf-8")


@torch.no_grad()
def run_reference(args):
    r, joint, h, mean, scale, field, source = setup(args)
    width = h.shape[1]
    z = joint[:, :width].contiguous()
    mean, scale = mean[:, :width], scale[:, :width]
    dist = Distribution(z)
    reader = Readout(r)
    stats = {}

    def add(name, normalized):
        stats[name] = dist.summary(normalized)
        reader.add(name, (normalized.double() * scale + mean).float())

    reader.add("ae", h)
    add("mean", z.mean(0).expand_as(z))
    for name in ("reference", "degree_rank", "feature_anchor"):
        reader.arrays[f"geometry_{name}/score"] = getattr(r["geometry"], name)
    inference_seeds = (1729, 2027, 6553)
    for seed in inference_seeds:
        e = noise_for(joint, seed)[:, :width].contiguous()
        add(f"gaussian-{seed}", z.mean(0) + z.std(0, unbiased=False) * e)
        perm = torch.randperm(len(z), device=z.device, generator=generator(seed + 1, z))
        add(f"permute-{seed}", z[perm])
        for steps in (1, 5, 20):
            add(f"flow{steps}-{seed}", sample(r, field, e, steps))
        if seed == inference_seeds[0]:
            published_steps = r["cfg"]["inference"]["sample_steps"]
            stats["target_clip_fraction"] = (z.abs() == 10).float().mean().item()
            key = f"flow{published_steps}-{seed}"
            with np.load(args.checkpoint / "scores.npz", allow_pickle=False) as original:
                for layer in ("raw", "score"):
                    new = reader.arrays[f"{key}/{layer}"].astype(np.float64)
                    old = original[layer].astype(np.float64)
                    reader.arrays[f"archived/{layer}"] = old
                    source[f"published_{layer}_relative_rms"] = float(
                        np.linalg.norm(old - new) / max(np.linalg.norm(old), 1e-12))
    source.update(published_steps=published_steps, distribution=stats)
    write_result(args.output, reader, source)

if __name__ == "__main__":
    run_reference(parser().parse_args())
