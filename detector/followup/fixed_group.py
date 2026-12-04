"""Prepare the standardized frozen latent target."""


def prepare_fixed_coordinates(runtime):
    """Return normalized joint, h, mean, scale using the original two-build order.

    No target cache is installed: subsequent training still executes _build_z.
    """
    import torch
    model, graph = runtime['model'], runtime['graph']
    with torch.no_grad():
        model._prepare_flow_coordinates(graph)
        joint, h, _ = model._build_z(graph.x, graph.edge_index)
        normalized, mean, scale = model._normalize_clip_with_stats(joint)
    if not (torch.isfinite(normalized).all() and torch.isfinite(h).all()
            and torch.isfinite(mean).all() and torch.isfinite(scale).all()
            and (scale > 0).all()):
        raise ValueError('Nonfinite or nonpositive fixed coordinate statistics')
    return normalized, h, mean, scale
