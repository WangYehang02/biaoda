"""Matched velocity-model training, Euler integration and latent diagnostics."""

import math
import time

import numpy as np
from sklearn.cluster import MiniBatchKMeans
import torch
from torch import nn


class Velocity(nn.Module):
    def __init__(self, latent_width, context_width, width):
        super().__init__()
        self.register_buffer("frequency", 2 * math.pi * torch.arange(1, 9).float())
        self.net = nn.Sequential(nn.Linear(latent_width + context_width + 17, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, latent_width))

    def forward(self, y, t, context):
        phase = t * self.frequency
        return self.net(torch.cat((y, t, phase.sin(), phase.cos(), context), dim=-1))


def gpu(array):
    return torch.as_tensor(array, device="cuda", dtype=torch.float32)


def standardize(context, support):
    data = np.asarray(context, dtype=np.float32)
    center = data[support].mean(0)
    scale = data[support].std(0).clip(.001)
    return np.clip((data-center)/scale, -10, 10)


def permute_partitions(context, mask, seed):
    rng = np.random.default_rng(seed)
    result = context.copy()
    for group in (mask, ~mask):
        rows = np.flatnonzero(group)
        result[rows] = context[rng.permutation(rows)]
    return result


def build_arms(contexts, z, train_z, mask, seed):
    """All arms share the architecture and reserved leakage-control slot."""
    width = max(c.shape[1] for c in contexts.values())
    d = z.shape[1]
    output = {}
    for name, context in contexts.items():
        a = np.zeros((len(z),width+d),np.float32)
        a[:,:context.shape[1]] = standardize(context,mask)
        output[name] = a
    base = output["combined"]
    output.update(unconditional=np.zeros_like(base),
                  shuffled_train=permute_partitions(base,mask,283713+seed))
    leak = base.copy()
    leak[:,width:] = z
    leak[mask,width:] = train_z[mask]
    output["leak_positive_control"] = leak
    return output


def fit(target, context, mask, seed, settings):
    begin = time.monotonic()
    z, c = gpu(target[mask]), gpu(context[mask])
    torch.manual_seed(497151+seed)
    model = Velocity(z.shape[1], c.shape[1], settings["width"]).cuda()
    batch_size = min(len(z), settings["batch_size"])
    rng = torch.Generator(device="cuda").manual_seed(29771+seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    for _ in range(settings["updates"]):
        ids = torch.randint(len(z),(batch_size,),device="cuda",generator=rng)
        target_z = z[ids]
        e = torch.randn(target_z.shape,device="cuda",generator=rng)
        t = torch.rand((batch_size,1),device="cuda",generator=rng)
        y = (1-t)*e+t*target_z
        loss = (model(y,t,c[ids])-(target_z-e)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
    return model.eval(), dict(seconds=time.monotonic()-begin, last_loss=float(loss.detach().item()),
                             parameters=sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def draw(model, context, eps, steps):
    result = []
    for c, e in zip(context.split(8192), eps.split(8192)):
        y = e
        for step in range(steps):
            t = y.new_full((len(y),1),step/steps)
            y = y + model(y,t,c)/steps
        result.append(y)
    return torch.cat(result).cpu().numpy()


@torch.no_grad()
def endpoint_errors(model,target,context,selected,seed):
    rng = torch.Generator(device="cuda").manual_seed(21190+seed)
    z, c = gpu(target[selected]), gpu(context[selected])
    if len(z)>8192:
        ids = torch.randperm(len(z),device="cuda",generator=rng)[:8192]
        z, c = z[ids], c[ids]
    eps = torch.randn(z.shape,device="cuda",generator=rng)
    errors = {}
    for at in (0.,.1,.25,.5,.75,.95,1.):
        t = z.new_full((len(z),1),at)
        y = (1-t)*eps+t*z
        errors[str(at)] = float((model(y,t,c)-(z-eps)).square().mean())
    return errors


class Moments:
    def __init__(self, target, groups):
        self.d = target.shape[1]
        rng = np.random.default_rng(7221)
        self.direction = rng.normal(size=(self.d,16))
        self.direction /= np.linalg.norm(self.direction,axis=0)
        self.items = []
        for group in np.unique(groups):
            rows = np.flatnonzero(groups==group)
            if len(rows)<12:
                continue
            if len(rows)>4096:
                rows = np.sort(rng.choice(rows,4096,replace=False))
            part = target[rows].astype(np.float64)
            center = part.mean(0)
            cov = self.cov(part,center)
            proj = np.sort(part@self.direction,axis=0)
            self.items.append((rows,center,cov,proj))
        assert self.items
        self.used = sum(len(rows) for rows,*_ in self.items)

    @staticmethod
    def cov(points,center):
        centered = points-center
        return (centered.T@centered)/len(points)

    def calculate(self, sampled):
        total = np.zeros(4)
        for rows, center, cov, target_proj in self.items:
            points = sampled[rows].astype(np.float64)
            m = points.mean(0)
            cur = self.cov(points,m)
            proj = np.sort(points@self.direction,axis=0)
            total += len(rows)*np.array([
                np.mean((proj-target_proj)**2),
                np.mean((m-center)**2),
                np.linalg.norm(cur-cov)/max(np.linalg.norm(cov),1e-8),
                np.trace(cur)/max(np.trace(cov),1e-8),
            ])
        avg = total/self.used
        return dict(sliced_w2=float(avg[0]**.5), conditional_mean_rmse=float(avg[1]**.5),
                    covariance_error=float(avg[2]), trace_ratio=float(avg[3]), rows=self.used,
                    cohorts=len(self.items))


def cohorts(context, mask):
    z = standardize(context, mask)
    small = min(10, len(z[mask])//32)
    if small<2:
        return np.zeros(len(z),int)
    return MiniBatchKMeans(n_clusters=small,random_state=1731,n_init=3,batch_size=1024).fit(z[mask]).predict(z)
