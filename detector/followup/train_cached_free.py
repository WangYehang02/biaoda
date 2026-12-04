"""Install a fixed latent cache for unconditional flow training."""

import time

import torch

import train_free_aux as paired


def install_cache(runtime, original_prepare, evidence):
    """Capture one draw-free graph target after setting the frozen statistics."""
    _, _, mean, scale = original_prepare(runtime)
    model, graph = runtime["model"], runtime["graph"]
    if model.ae.training or any(p.requires_grad for p in model.ae.parameters()):
        raise ValueError("An immutable graph target requires a frozen eval-mode AE")
    if any(p.requires_grad for p in model.gate_module.parameters()):
        raise ValueError("An immutable graph target requires a frozen residual gate")
    torch.cuda.synchronize()
    started = time.monotonic()
    cpu_state = torch.random.get_rng_state()
    gpu_state = torch.cuda.get_rng_state()
    original_normalize = model._normalize_clip_with_stats
    with torch.no_grad():
        z, h, residual = model._build_z(graph.x, graph.edge_index)
        normalized, _, _ = original_normalize(z)
    if not (torch.equal(cpu_state, torch.random.get_rng_state())
            and torch.equal(gpu_state, torch.cuda.get_rng_state())):
        raise ValueError("Graph target construction advanced RNG")
    if not all(torch.isfinite(v).all().item() for v in (z, h, residual, normalized)):
        raise ValueError("Cannot cache a nonfinite target")
    torch.cuda.synchronize()
    evidence.update(cache_build_seconds=time.monotonic() - started, target_build_advanced_rng=False,
                    repeated_build_calls=0, repeated_normalization_calls=0,
                    cached_joint=paired.array_record(z.cpu().numpy()),
                    cached_normalized=paired.array_record(normalized.cpu().numpy()))
    axes = (graph.x.data_ptr(), graph.edge_index.data_ptr())
    versions = (z._version, h._version, residual._version, normalized._version)

    def fixed_build(features, edges):
        if (features.data_ptr(), edges.data_ptr()) != axes or model.ae.training:
            raise ValueError("Cached target called with a changed graph or AE mode")
        if (z._version, h._version, residual._version, normalized._version) != versions:
            raise ValueError("Cached target was modified in place")
        evidence["repeated_build_calls"] += 1
        return z, h, residual

    def fixed_normalize(inputs):
        if inputs is z:
            evidence["repeated_normalization_calls"] += 1
            center, spread = model._flow_statistics
            return normalized, center, spread
        return original_normalize(inputs)

    model._build_z = fixed_build
    model._normalize_clip_with_stats = fixed_normalize
    return normalized, h, mean, scale
