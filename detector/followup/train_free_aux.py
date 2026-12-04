"""Canonical score fingerprints and the H-only training sampler bypass."""

from contextlib import contextmanager
import hashlib

import numpy as np


def array_record(value):
    value = np.ascontiguousarray(value)
    return dict(dtype=str(value.dtype), shape=list(value.shape),
                canonical_sha256=hashlib.sha256(value.tobytes()).hexdigest())


@contextmanager
def auxiliary_sampler(detector, velocity, mode, counts):
    """Intercept only the original free trainer's ten-step auxiliary call.

    The torch.randn_like(z) immediately before this call remains in the original
    trainer. No RNG is drawn here. Its loss, update, clock and checkpoint rules
    are untouched. The original prototype update also remains and is discarded
    as a deployable context: this process has no conditional fit/readout.
    """
    original = detector.sample_flow_matching

    def replacement(velocity_fn, x_0, num_steps=100, proto=None, proto_alpha=None):
        if velocity_fn is not velocity or num_steps != 10 or proto is not None or proto_alpha is not None:
            raise ValueError('Unexpected auxiliary sampler call contract')
        counts['auxiliary_calls_entered'] += 1
        if mode == 'original_aux_control':
            value = original(velocity_fn, x_0, num_steps=num_steps, proto=proto, proto_alpha=proto_alpha)
        elif mode == 'noise_aux_elided':
            value = x_0
        else:
            raise ValueError('Unknown A1 mode')
        counts['auxiliary_calls_returned'] += 1
        # Count whole-graph Euler steps, not the backend's internal row chunks.
        counts['auxiliary_full_graph_sampler_steps_returned'] += 10 if mode == 'original_aux_control' else 0
        return value

    detector.sample_flow_matching = replacement
    try:
        yield
    finally:
        detector.sample_flow_matching = original
