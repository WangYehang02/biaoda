"""Fit FMGAD-H on one registered graph and seed, or validate its input files."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time


ROOT = Path(__file__).resolve().parent


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bundle_member(root, relative):
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path


def checked_file(root, relative, expected):
    path = bundle_member(root, relative)
    if file_sha256(path) != expected:
        raise ValueError(f'Hash mismatch: {relative}')
    return path


def load_graph(path, registration):
    import numpy as np

    with np.load(path, allow_pickle=False) as input_data:
        if set(input_data.files) != {'x', 'edge_index'}:
            raise ValueError('The graph archive must contain only x and edge_index')
        x, edge = input_data['x'], input_data['edge_index']
    if (x.shape != (registration['nodes'], registration['features'])
            or edge.shape != (2, registration['edge_entries'])):
        raise ValueError('Registered feature or edge shape mismatch')
    if x.dtype.kind not in 'uif' or not np.isfinite(x).all():
        raise ValueError('Features must be finite, real arrays')
    if edge.dtype.kind not in 'ui' or (edge.size and (edge.min() < 0 or edge.max() >= len(x))):
        raise ValueError('edge_index must contain valid integer node IDs')
    return x, edge


def verify_input(path, registration):
    import numpy as np

    digest = file_sha256(path)
    x, edge = load_graph(path, registration)
    if digest == registration['input_sha256']:
        return x, edge, digest, 'archive'
    expected = registration.get('arrays')
    if expected is None:
        raise ValueError(f'Input archive hash mismatch: {path}')
    for name, array in (('x', x), ('edge_index', edge)):
        canonical = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        array_digest = hashlib.sha256(canonical).hexdigest()
        identity = dict(dtype=str(array.dtype), shape=list(array.shape), sha256=array_digest)
        if identity != expected[name]:
            raise ValueError(f'Input array identity mismatch for {name}: {path}')
    return x, edge, digest, 'arrays'


def load_geometry(directory, dataset, registration):
    import numpy as np

    record = registration.get('geometry')
    if record is None:
        return None
    if record['archive_graph_sha256'] != registration['archive_sha256']:
        raise ValueError('The frozen geometry references a different graph')
    path = checked_file(directory, f'{dataset}.npz', record['geometry_sha256'])
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {'reference', 'feature'}:
            raise ValueError('Frozen geometry must contain reference and feature')
        reference, feature = data['reference'], data['feature']
    if any(array.shape != (registration['nodes'],) or not np.isfinite(array).all()
           for array in (reference, feature)):
        raise ValueError('Frozen geometry is incompatible with the registered graph')
    return reference, feature, record['geometry']


def construct(seed, cfg, x, edge, geometry_cache, backbone, output, deadline):
    """Set up the same frozen encoder, decoding and graph-only references as the original study."""
    import numpy as np
    import torch
    from torch_geometric.data import Data
    from torch_geometric.utils import to_dense_adj
    from historical_runtime import seed_all
    from ae_reconstruction import train_new_ae

    native = cfg['family'] == 'native'
    package = backbone / ('fmgad' if native else 'external/code/fmgad')
    sys.path.insert(0, str(package.parent))
    sys.path.insert(1, str(backbone / 'external/code'))
    from fmgad import detector
    from fmgad.detector import ResFlowGAD
    from fmgad.geometry_polarity import GeometryState, prepare_geometry, score_geometry
    from fmgad.graph_ops import smooth_scores_by_graph
    from fmgad.graph_polarity import midrank
    from fmgad.models import FlowMatchingModel, GraphAE, MLPFlowMatching

    torch.set_num_threads(1)
    backend = cfg['runtime']['backend']
    if backend.startswith('gram'):
        import blocked_virtual
        import sparse_execution
        sparse_execution.install()
        blocked_virtual.install()
    elif backend == 'sparse_gcn':
        import sparse_gcn
        sparse_gcn.install()
    if 'static_sparse' in backend:
        import static_sparse_mm
        static_sparse_mm.install()
    os.environ.update(FMGAD_STRUCTURE_GRAM=str(int(backend.startswith('gram'))),
                      FMGAD_ZERO_NORM_SUBGRADIENT=str(int(backend.endswith('zero_subgradient'))))
    if not native:
        import chunked_flow
        from stable_residuals import compute_dual_residuals_with_degree
        chunked_flow.install(block_size=8192)

        def stable_residuals(h, edge):
            return compute_dual_residuals_with_degree(h, edge, stable=True)

        detector.compute_dual_residuals_with_degree = stable_residuals
    model = ResFlowGAD(**dict(cfg['model'], corrected_flow=True))
    for key, value in cfg['inference'].items():
        setattr(model, key, value)
    model.hid_dim = model.hid_dim or max(1, 2 ** int(math.log2(x.shape[1]) - 1))
    if model.hid_dim != cfg['graph']['resolved_hidden_width']:
        raise ValueError('Resolved hidden width differs from frozen configuration')
    seed_all(seed)
    model.ae = GraphAE(x.shape[1], model.hid_dim, dropout=model.ae_dropout,
                       act=torch.nn.LeakyReLU(.1)).cuda()
    model.gate_module = model.gate_module.cuda()
    graph = Data(x=torch.from_numpy(x).float().cuda(), edge_index=torch.from_numpy(edge).long().cuda())
    # The instrumented AE trainer uses the historical fields for provenance only.
    # Zero and None denote the absence of a historical checkpoint in this run.
    ae_record = train_new_ae(model, graph, output, deadline_epoch=deadline,
                             expected_old_sha256=None, historical_epoch=0)
    model.ae.eval()
    model.ae.requires_grad_(False)
    model.gate_module.requires_grad_(False)

    if geometry_cache is None:
        geometry = prepare_geometry(x, edge)
    else:
        reference, feature, diagnostics = geometry_cache
        degree = np.bincount(edge[1, edge[0] != edge[1]], minlength=len(x))
        geometry = GeometryState(reference, degree, midrank(degree), diagnostics, feature)

    if backend.startswith('gram'):
        from sparse_structure import reconstruction_score, structure_target_for
        structure = structure_target_for(model, graph.edge_index, len(x))

        def decode(latent):
            return reconstruction_score(model.ae, graph.x, latent, graph.edge_index, structure, model.ae_alpha)
    else:
        structure = to_dense_adj(graph.edge_index, max_num_nodes=len(x))[0]

        def decode(latent):
            xp, sp = model.ae.decode(latent, graph.edge_index)
            return model.ae.loss_func(graph.x, xp, structure, sp, model.ae_alpha)

    return dict(model=model, graph=graph, detector=detector, cfg=cfg, geometry=geometry,
                decode=decode, smooth=smooth_scores_by_graph, geometry_score=score_geometry,
                FlowMatchingModel=FlowMatchingModel, MLPFlowMatching=MLPFlowMatching, ae_record=ae_record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('seed', type=int)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', type=Path, help='New directory for a training run')
    parser.add_argument('--geometry-dir', type=Path, help='Optional directory of frozen external geometry arrays')
    parser.add_argument('--check-only', action='store_true', help='Validate inputs and release hashes without training')
    parser.add_argument('--wall-seconds', type=int, default=2400)
    args = parser.parse_args()
    if args.wall_seconds <= 0:
        parser.error('Wall time must be positive')
    if not args.check_only and args.output is None:
        parser.error('--output is required for training')
    started = time.monotonic()
    deadline = time.time() + args.wall_seconds
    bundle_path = ROOT / 'bundle_manifest.json'
    bundle = json.loads(bundle_path.read_text(encoding='utf-8'))
    if args.dataset not in bundle['datasets'] or args.seed not in bundle['seeds']:
        parser.error('Dataset and seed must lie in the registered release grid')
    record = bundle['graphs'][args.dataset]
    for relative, digest in bundle['files'].items():
        checked_file(ROOT, relative, digest)
    input_sha = record['input_sha256']
    graph_file = bundle_member(args.inputs, f'{args.dataset}.npz')
    config_path = ROOT / f'configs/{args.dataset}.json'
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    if cfg['dataset'] != args.dataset or cfg['graph']['input_sha256'] != input_sha:
        raise ValueError('Dataset config and input manifest disagree')
    x, edge, input_file_sha, input_verification = verify_input(graph_file, record)
    geometry_cache = load_geometry(args.geometry_dir, args.dataset, record) if args.geometry_dir else None
    if args.check_only:
        print(f'Validated {args.dataset} seed {args.seed}: {len(x)} nodes, {edge.shape[1]} stored edges '
              f'({input_verification})')
        return

    os.environ['FMGAD_REUSE_CHECKPOINTS'] = '0'
    sys.path[:0] = [str(ROOT / 'method'), str(ROOT / 'followup')]

    import numpy as np
    import torch
    import torch_geometric
    from ae_reconstruction import state_sha
    from historical_runtime import seed_all
    from train_free_aux import array_record, auxiliary_sampler
    from train_hidden_free import hidden_target, project_initialization, score_hidden
    from training_trace import trace_training

    if not torch.cuda.is_available():
        raise RuntimeError('Training requires a CUDA-capable PyTorch environment')
    args.output.mkdir(parents=True, exist_ok=False)
    fit_dir = args.output / 'fit'
    fit_dir.mkdir()
    print(f'Start {args.dataset} seed {args.seed} on {torch.cuda.get_device_name()}', flush=True)
    runtime = construct(args.seed, cfg, x, edge, geometry_cache, ROOT / 'backbone', args.output, deadline)
    del x, edge
    model, graph, detector = runtime['model'], runtime['graph'], runtime['detector']
    ae_sha = state_sha(model.ae)
    if ae_sha != runtime['ae_record']['selected_state_sha256']:
        raise ValueError('Loaded autoencoder differs from the selected fresh checkpoint')
    print(f'AE ready {args.dataset} seed {args.seed}', flush=True)
    goal, cache = {}, {}
    normed, mean, scale = hidden_target(runtime, goal, cache)
    width = goal['width']
    Flow, Velocity = runtime['FlowMatchingModel'], runtime['MLPFlowMatching']
    seed_all(args.seed)
    joint = Flow(Velocity(2 * width, dim_t=512, cond_dim=None), 2 * width).cuda()
    parent_initial = state_sha(joint)
    with torch.random.fork_rng(devices=[graph.x.device]):
        model.dm = Flow(Velocity(width, dim_t=512, cond_dim=None), width).cuda()
    project_initialization(joint, model.dm, width)
    del joint
    initial = state_sha(model.dm)
    counts_aux = dict(auxiliary_calls_entered=0, auxiliary_calls_returned=0,
                      auxiliary_full_graph_sampler_steps_returned=0)
    torch.cuda.synchronize()
    fit_start = time.monotonic()
    with auxiliary_sampler(detector, model.dm.velocity_fn, 'noise_aux_elided', counts_aux):
        with trace_training(detector, fit_dir, 'free', initial, deadline) as counts:
            model._train_dm_free(graph, str(fit_dir))
    torch.cuda.synchronize()
    fit_seconds = time.monotonic() - fit_start
    if counts_aux['auxiliary_calls_returned'] != counts['optimizer_steps'] or state_sha(model.ae) != ae_sha:
        raise ValueError('Hidden-flow training changed the fixed autoencoder or auxiliary policy')
    checkpoint = fit_dir / 'dm_self.pt'
    model.dm.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    raw, score, scoring = score_hidden(runtime, normed, mean, scale)
    if time.time() >= deadline:
        raise TimeoutError('Hidden-only fit or scoring exceeded the deadline')
    score_path = args.output / 'scores.npz'
    np.savez_compressed(score_path, score=score, raw=raw)
    environment = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                       torch_geometric=torch_geometric.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(), host=platform.node())
    receipt = dict(status='complete', candidate='hidden_only_cached_free', dataset=args.dataset, seed=args.seed,
                   input_sha256=input_sha, input_file_sha256=input_file_sha, input_verification=input_verification,
                   nodes=record['nodes'], config_sha256=file_sha256(config_path),
                   bundle_manifest_sha256=file_sha256(bundle_path), labels_read=False, new_ae_fits=1,
                   new_conditional_fits=0, new_flow_fits=1, environment=environment,
                   backend=cfg['runtime']['backend'], ae_state_sha256=ae_sha,
                   ae_record_sha256=file_sha256(args.output / 'ae_record.json'),
                   ae_checkpoint_sha256=runtime['ae_record']['selected_checkpoint_sha256'],
                   hidden_target=goal, cache=cache, joint_initial_state_sha256=parent_initial,
                   initial_state_sha256=initial, final_state_sha256=state_sha(model.dm),
                   checkpoint_sha256=file_sha256(checkpoint), aux=counts_aux, steps=dict(counts),
                   fit_seconds=fit_seconds, elapsed_seconds=time.monotonic() - started, scoring=scoring,
                   scores_sha256=file_sha256(score_path), array=array_record(score),
                   geometry_source='recomputed_from_graph' if geometry_cache is None else 'frozen_external',
                   geometry_sha256=None if geometry_cache is None else record['geometry']['geometry_sha256'])
    with (args.output / 'receipt.json').open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(f'Complete {args.dataset} seed {args.seed} after {receipt["elapsed_seconds"]:.1f} seconds', flush=True)


if __name__ == '__main__':
    main()
