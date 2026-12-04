"""Hidden-only coordinates, initialization, and scoring."""

import numpy as np
import torch

from fixed_group import prepare_fixed_coordinates
from train_cached_free import install_cache
from train_free_aux import array_record


def project_initialization(joint, hidden, width):
    """Keep shared parameters and take the hidden block of the endpoint layers."""
    state = dict(joint.state_dict())
    state['velocity_fn.proj_x.weight'] = state['velocity_fn.proj_x.weight'][:, :width]
    state['velocity_fn.mlp.6.weight'] = state['velocity_fn.mlp.6.weight'][:width]
    state['velocity_fn.mlp.6.bias'] = state['velocity_fn.mlp.6.bias'][:width]
    hidden.load_state_dict(state, strict=True)


def hidden_target(runtime, goal, cache):
    model = runtime['model']
    width = model.hid_dim
    normed, h, mean, scale = install_cache(runtime, prepare_fixed_coordinates, cache)
    normed = normed[:, :width].contiguous()
    mean, scale = mean[:, :width].contiguous(), scale[:, :width].contiguous()
    fixed_build = model._build_z
    versions = h._version, normed._version

    def build(x, edges):
        fixed_build(x, edges)  # Ensure these are still the cache's graph and eval-mode AE.
        if (h._version, normed._version) != versions:
            raise ValueError('Hidden coordinates were modified in place')
        return h, h, None  # Free trainer consumes the joint target and encoder coordinates only.

    def normalize(inputs):
        if inputs is not h:
            raise ValueError('Hidden coordinate normalization received an unexpected tensor')
        cache['repeated_normalization_calls'] += 1
        return normed, mean, scale

    model._build_z = build
    model._normalize_clip_with_stats = normalize
    goal.update(width=width, normalized=array_record(normed.cpu().numpy()),
                setup_constructs_original_statistics=True)
    return normed, mean, scale


@torch.no_grad()
def score_hidden(runtime, target, mean, scale):
    model, graph = runtime['model'], runtime['graph']
    model.dm.eval()
    n, width = target.shape
    generator = torch.Generator(device=graph.x.device).manual_seed(1729)
    joint_noise = torch.randn((n, 2 * width), device=graph.x.device, dtype=target.dtype, generator=generator)
    noise = joint_noise[:, :width].contiguous()
    del joint_noise
    steps = runtime['cfg']['inference']['sample_steps']
    generated = runtime['detector'].sample_flow_matching(model.dm.velocity_fn, noise, num_steps=steps)
    latent = (generated.double() * scale + mean).to(generated.dtype)
    raw = runtime['decode'](latent)
    raw = runtime['smooth'](raw, graph.edge_index,
                            runtime['cfg']['inference']['score_smoothing_alpha'], raw.device).cpu().numpy()
    score, head = runtime['geometry_score'](raw, runtime['geometry'])
    if (not torch.isfinite(generated).all() or raw.shape != (n,) or score.shape != (n,)
            or not np.isfinite(raw).all() or not np.isfinite(score).all()):
        raise ValueError('Invalid hidden-only readout')
    return raw, score, dict(noise_seed=1729, noise_scope='Hidden columns of original joint draw',
                            sampler_steps=steps, geometry_diagnostics=head)
