"""Audit hooks around the original trainer. No loss/optimizer/RNG rewriting."""
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import random
import time
import numpy as np
import torch


def rng_hashes():
    h = lambda b: hashlib.sha256(b).hexdigest()
    n = np.random.get_state()
    return dict(python=h(repr(random.getstate()).encode()),
                numpy=h(n[0].encode()+n[1].tobytes()+repr(n[2:]).encode()),
                torch_cpu=h(torch.get_rng_state().numpy().tobytes()),
                torch_cuda=[h(s.cpu().numpy().tobytes()) for s in torch.cuda.get_rng_state_all()])


def epoch_locals():
    frame = inspect.currentframe()
    try:
        for _ in range(20):
            frame = frame.f_back
            if frame is None: break
            if frame.f_code.co_name in ('_train_dm_free', '_train_dm_proto'):
                loc = frame.f_locals
                return int(loc['epoch']), float(loc['loss'].detach().cpu()) if 'loss' in loc else None
        raise RuntimeError('Audit hook is outside the original historical trainer')
    finally:
        del frame


@contextmanager
def trace_training(detector_module, folder, fit_name, initial_state_sha256, deadline_epoch):
    """Capture loss/step/save events and final selected optimizer audit state.

    Epoch numbering is the original zero-based flow loop. Loss events include
    the fresh loss result; optimizer events refer to the same source frame.
    Nonfinite losses reaching the loss hook remain visible. Pre-loss nonfinite-z
    skips and the original free-sampler nonfinite->z fallback are NOT fully
    observed by these hooks; those behaviors remain in the original trainer.
    Every RNG snapshot is read-only.
    Only the latest selected optimizer state is retained, like the original
    best-weight checkpoint; earlier save events keep hashes, not full tensors.
    """
    folder = Path(folder)
    trace = folder/(fit_name+'_trace.jsonl')
    if trace.exists(): raise FileExistsError(trace)
    original_adam, original_save = torch.optim.Adam, torch.save
    loss_names = ('flow_matching_loss','conditional_flow_matching_loss')
    originals = {name:getattr(detector_module,name) for name in loss_names}
    optimizers=[]; counts={'loss_calls':0,'optimizer_steps':0,'checkpoint_saves':0}
    def event(kind, **fields):
        with trace.open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(kind=kind,fit=fit_name,**fields),allow_nan=False)+'\n')
    def deadline():
        if time.time() >= deadline_epoch:
            raise TimeoutError('Registered training deadline reached')
    class AuditedAdam(original_adam):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);optimizers.append(self)
        def step(self,*args,**kwargs):
            deadline(); epoch,loss=epoch_locals();before=rng_hashes()
            result=super().step(*args,**kwargs)
            after=rng_hashes();assert before==after
            counts['optimizer_steps']+=1
            event('optimizer_step',epoch=epoch,loss=loss,step=counts['optimizer_steps'],
                  learning_rates=[p['lr'] for p in self.param_groups],rng_before=before,rng_after=after)
            return result
    def wrap_loss(fn):
        def loss(*args,**kwargs):
            deadline();epoch,_=epoch_locals();before=rng_hashes()
            result=fn(*args,**kwargs);after=rng_hashes()
            value=float(result.detach().cpu());counts['loss_calls']+=1
            event('loss',epoch=epoch,value=value if np.isfinite(value) else None,
                  finite=bool(np.isfinite(value)),rng_before=before,rng_after=after)
            return result
        return loss
    def save(obj,path,*args,**kwargs):
        target=Path(path).resolve();target.relative_to(folder.resolve())
        epoch,loss=epoch_locals();before=rng_hashes()
        result=original_save(obj,path,*args,**kwargs)
        digest=hashlib.sha256(target.read_bytes()).hexdigest()
        # No scientific state is restored or selected from this audit sidecar.
        optimizer=optimizers[0]
        original_save({'optimizer_state_dict':optimizer.state_dict(),
                       'epoch':epoch,'loss':loss,'rng':before,
                       'weight_checkpoint_sha256':digest,
                       'initial_state_sha256':initial_state_sha256},
                      folder/(fit_name+'_selected_optimizer.pt'))
        after=rng_hashes();assert before==after
        counts['checkpoint_saves']+=1
        event('selected_checkpoint',epoch=epoch,loss=loss,checkpoint=target.name,
              checkpoint_sha256=digest,optimizer_steps=counts['optimizer_steps'],rng=before)
        return result
    torch.optim.Adam=AuditedAdam;torch.save=save
    for name,fn in originals.items():setattr(detector_module,name,wrap_loss(fn))
    event('start',initial_state_sha256=initial_state_sha256,rng=rng_hashes())
    try:
        yield counts
        event('complete',**counts,rng=rng_hashes())
    except BaseException as exc:
        event('failed',exception=repr(exc),**counts)
        raise
    finally:
        torch.optim.Adam=original_adam;torch.save=original_save
        for name,fn in originals.items():setattr(detector_module,name,fn)
