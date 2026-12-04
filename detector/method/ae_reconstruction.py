"""Observe the original AE trainer without changing updates or selection."""
import hashlib
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch
from training_trace import rng_hashes


def state_sha(module):
    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(key.encode()); digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode()); digest.update(array.tobytes())
    return digest.hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def caller_epoch():
    frame = inspect.currentframe()
    try:
        for _ in range(20):
            frame = frame.f_back
            if frame is None:
                break
            if frame.f_code.co_name == '_train_ae_once':
                return int(frame.f_locals['epoch']), frame.f_locals.get('loss')
        raise RuntimeError('AE audit hook outside original _train_ae_once')
    finally:
        del frame


def train_new_ae(model, graph, output, *, deadline_epoch,
                 expected_old_sha256, historical_epoch):
    output = Path(output)
    folder = output / 'ae_checkpoints'
    folder.mkdir(exist_ok=False)
    trace = output / 'ae_trace.jsonl'
    if trace.exists() or (output / 'ae_record.json').exists():
        raise FileExistsError('No Fresh AE retry or output replacement')
    initial = state_sha(model.ae)
    gate_before = state_sha(model.gate_module)
    original_adam, original_save = torch.optim.Adam, torch.save
    counts = dict(epochs_started=0, optimizer_steps=0, checkpoint_saves=0)
    started = time.monotonic()

    def deadline():
        if time.time() >= deadline_epoch:
            raise TimeoutError('Fresh AE deadline reached')

    def event(kind, **fields):
        with trace.open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(kind=kind, **fields), allow_nan=False) + '\n')

    class AuditedAdam(original_adam):
        def zero_grad(self, *args, **kwargs):
            deadline()
            epoch, _ = caller_epoch()
            counts['epochs_started'] += 1
            event('epoch_started', epoch=epoch)
            return super().zero_grad(*args, **kwargs)

        def step(self, *args, **kwargs):
            deadline()
            epoch, loss = caller_epoch()
            value = float(loss.detach().cpu())
            result = super().step(*args, **kwargs)
            counts['optimizer_steps'] += 1
            event('optimizer_step', epoch=epoch, step=counts['optimizer_steps'],
                  pre_update_loss=value if np.isfinite(value) else None,
                  learning_rates=[group['lr'] for group in self.param_groups])
            return result

    def save(obj, path, *args, **kwargs):
        deadline()
        target = Path(path).resolve()
        target.relative_to(folder.resolve())
        epoch, loss = caller_epoch()
        if target.name != str(epoch) + '.pt':
            raise ValueError('Unexpected historical AE checkpoint path')
        result = original_save(obj, path, *args, **kwargs)
        counts['checkpoint_saves'] += 1
        event('selected_checkpoint', epoch=epoch,
              pre_update_loss=float(loss.detach().cpu()),
              checkpoint=target.name, sha256=file_sha(target),
              optimizer_steps=counts['optimizer_steps'])
        return result

    event('start', initial_state_sha256=initial, gate_state_sha256=gate_before,
          rng=rng_hashes(), max_epochs=model.ae_epochs, patience=model.patience)
    try:
        deadline()
        torch.optim.Adam, torch.save = AuditedAdam, save
        selected_epoch = model._train_ae_once(graph, str(folder))
        deadline()
    except BaseException as exc:
        event('failed', exception=repr(exc), **counts)
        raise
    finally:
        torch.optim.Adam, torch.save = original_adam, original_save
    if selected_epoch <= 0:
        raise RuntimeError('Original AE trainer did not return a finite selection')
    selected = folder / (str(selected_epoch) + '.pt')
    # Load the original trainer's own selected checkpoint, never historical epoch.
    model.ae.load_state_dict(torch.load(selected, map_location=next(model.ae.parameters()).device, weights_only=True)['state_dict'], strict=True)
    gate_after = state_sha(model.gate_module)
    if gate_after != gate_before:
        raise RuntimeError('AE training changed the configuration-only gate')
    selected_hash = file_sha(selected)
    record = dict(status='complete', ae_training_calls=1,
                  source_kind='fresh_recipe_refit', elapsed_seconds=time.monotonic()-started,
                  initial_state_sha256=initial, selected_state_sha256=state_sha(model.ae),
                  selected_epoch=int(selected_epoch), selected_checkpoint_path=str(selected),
                  selected_checkpoint_sha256=selected_hash,
                  historical_selected_epoch=int(historical_epoch),
                  historical_expected_file_sha256=expected_old_sha256,
                  historical_expected_tensor_state_sha256=None,
                  selected_file_matches_historical=selected_hash == expected_old_sha256,
                  hash_match_does_not_change_stage_or_selection=True,
                  gate_state_sha256_before=gate_before, gate_state_sha256_after=gate_after,
                  gate_not_optimized_by_ae=True, actual_counts=dict(counts),
                  checkpoints=[dict(path=str(p), sha256=file_sha(p), bytes=p.stat().st_size)
                               for p in sorted(folder.glob('*.pt'))],
                  activation='leaky_relu_0.1', original_trainer_selection_unchanged=True,
                  labels_read=False)
    event('complete', selected_epoch=int(selected_epoch),
          selected_checkpoint_sha256=selected_hash, rng=rng_hashes(), **counts)
    record['trace_sha256'] = file_sha(trace)
    with (output / 'ae_record.json').open('x', encoding='utf8') as stream:
        stream.write(json.dumps(record, indent=2, allow_nan=False) + '\n')
    return record
