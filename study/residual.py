"""Matched residual-input and auxiliary-gradient interventions on a frozen AE."""

import copy
import math
import time

import torch
from torch.nn import functional as F

from reference import Distribution, Readout, generator, noise_for, parser, sample, setup, write_result


ARMS = ("hidden", "joint_block", "joint_full", "joint_permute", "hidden_input_aux")
DIAGNOSTIC_TIMES = (0., .05, .15, .35, .55, .75, .95, 1.)


def forward_blocks(model, x, t, width, block_aux=False):
    # The published model has a final linear layer as its only task-specific parameters.
    latent = model.mlp[:6](model.proj_x(x) + model.time_embed(
        model.map_time(t.flatten() * 1000).reshape(len(t), 2, -1).flip(1).reshape(len(t), -1)))
    head = model.mlp[6]
    h = F.linear(latent, head.weight[:width], head.bias[:width])
    r = F.linear(latent.detach() if block_aux else latent, head.weight[width:], head.bias[width:])
    return h, r


def input_for(arm, values, width):
    if arm == "hidden":
        return values[:, :width]
    if arm == "hidden_input_aux":
        return torch.cat((values[:, :width], torch.zeros_like(values[:, width:])), dim=1)
    return values


def batch_at(target, random, count, *, at=None, reshuffle=False):
    if reshuffle or count < len(target):
        ids = torch.randint(len(target), (count,), device=target.device, generator=random)
        endpoint = target[ids]
    else:
        endpoint = target
    e = torch.randn(endpoint.shape, device=target.device, generator=random)
    t = (torch.rand(len(endpoint), 1, device=target.device, generator=random)
         if at is None else endpoint.new_full((len(endpoint), 1), at))
    return (1 - t) * e + t * endpoint, t, endpoint - e


def losses(model, arm, state, t, speed, width):
    inputs = input_for(arm, state, width)
    if arm == "hidden":
        return F.mse_loss(model(inputs, t), speed[:, :width]), None
    h, r = forward_blocks(model, inputs, t, width, block_aux=(arm == "joint_block"))
    return F.mse_loss(h, speed[:, :width]), F.mse_loss(r, speed[:, width:])


def gradient_probe(model, target, arm, width, step, *, count):
    if arm != "joint_full":
        return []
    shared = [p for name, p in model.named_parameters() if not name.startswith("mlp.6.")]
    records = []
    for i, at in enumerate((0., .15, .5, .85, None)):
        random = generator(9897 + i, target)
        state, t, speed = batch_at(target, random, count, at=at, reshuffle=True)
        lh, lr = losses(model, arm, state, t, speed, width)
        gh = torch.autograd.grad(lh, shared, retain_graph=True)
        gr = torch.autograd.grad(lr, shared)
        dot = sum((h * r).sum() for h, r in zip(gh, gr)).item()
        hh = sum(g.square().sum() for g in gh).item()
        rr = sum(g.square().sum() for g in gr).item()
        records.append(dict(step=step, t="uniform" if at is None else at,
                            cosine=dot / max(math.sqrt(hh * rr), 1e-15),
                            relative_aux_norm=math.sqrt(rr / max(hh, 1e-15)),
                            aux_over_hidden_descent=dot / max(hh, 1e-15)))
    return records


@torch.no_grad()
def validation(model, target, arm, width):
    results = {}
    for i, at in enumerate(DIAGNOSTIC_TIMES + (None,)):
        rng = generator(36073 + i, target)
        values = [losses(model, arm, *batch_at(target, rng, min(len(target), 4096), at=at,
                                              reshuffle=True), width)
                  for _ in range(4)]
        results["uniform" if at is None else str(at)] = dict(
            hidden_mse=sum(float(h) for h, _ in values) / len(values),
            residual_mse=None if values[0][1] is None else sum(float(r) for _, r in values) / len(values))
    return results


def train(model, target, arm, width, args):
    rng = generator(210000 + args.seed, target)
    optim = torch.optim.Adam(model.parameters(), lr=0.0025)
    schedule = torch.optim.lr_scheduler.StepLR(optim, 100, gamma=0.5)
    batch_size = min(args.batch_size, len(target))
    probe = gradient_probe(model, target, arm, width, 0, count=batch_size)
    intervals = {50, 200, 400, args.updates}
    for i in range(1, args.updates + 1):
        h, r = losses(model, arm, *batch_at(target, rng, batch_size), width)
        loss = h if r is None else (h + r) * .5
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
        optim.step()
        schedule.step()
        if i in intervals:
            probe.extend(gradient_probe(model, target, arm, width, i, count=batch_size))
    return model.eval(), probe


@torch.no_grad()
def score_arm(runtime, reader, dist, arm, model, target, mean, scale, width, steps):
    class Field(torch.nn.Module):
        def __init__(self, velocity):
            super().__init__()
            self.velocity = velocity

        def forward(self, x, t, **_):
            return self.velocity(input_for(arm, x, width), t)

    field = Field(model).eval()
    stats = {}
    for seed in (1729, 2027):
        noise = noise_for(target, seed)
        init = noise[:, :width].contiguous() if arm == "hidden" else noise
        for k in sorted({1, steps, 20}):
            z = sample(runtime, field, init, k)[:, :width].contiguous()
            name = f"{arm}-k{k}-{seed}"
            stats[name] = dist.summary(z)
            reader.add(name, (z.double() * scale + mean).float())
        if arm != "hidden":
            swapped = torch.cat((noise[:, :width], noise_for(target, seed + 1000)[:, width:]), dim=1)
            original = sample(runtime, field, init, 1)[:, :width]
            changed = sample(runtime, field, swapped, 1)[:, :width]
            stats[f"noise_r_effect-{seed}"] = ((original - changed).square().mean()
                                                / (2 * dist.trace)).item()
    return stats


def main():
    p = parser()
    p.add_argument("--updates", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=4096)
    args = p.parse_args()
    torch.set_float32_matmul_precision("high")
    runtime, target, h, mean, scale, pretrained, source = setup(args)
    del pretrained
    width = h.shape[1]
    steps = runtime["cfg"]["inference"]["sample_steps"]
    reader, dist = Readout(runtime), Distribution(target[:, :width])
    mean, scale = mean[:, :width], scale[:, :width]
    torch.manual_seed(args.seed)
    parent = runtime["MLPFlowMatching"](2 * width).cuda()
    hidden = runtime["MLPFlowMatching"](width).cuda()
    state = dict(parent.state_dict())
    state["proj_x.weight"] = state["proj_x.weight"][:, :width]
    state["mlp.6.weight"] = state["mlp.6.weight"][:width]
    state["mlp.6.bias"] = state["mlp.6.bias"][:width]
    hidden.load_state_dict(state)
    with torch.no_grad():
        check, times, _ = batch_at(target, generator(549, target), min(len(target), 256))
        h_check, r_check = forward_blocks(parent, check, times, width)
        assert torch.allclose(torch.cat((h_check, r_check), dim=1), parent(check, times),
                              atol=1e-5, rtol=1e-4)

    perm = torch.randperm(len(target), device=target.device, generator=generator(725, target))
    shuffled = torch.cat((target[:, :width], target[perm, width:]), dim=1)
    records = {}
    for arm in ARMS:
        started = time.monotonic()
        model = copy.deepcopy(hidden if arm == "hidden" else parent)
        model, probe = train(model, shuffled if arm == "joint_permute" else target, arm, width, args)
        scores = score_arm(runtime, reader, dist, arm, model, target, mean, scale, width, steps)
        validation_target = shuffled if arm == "joint_permute" else target
        records[arm] = dict(validation=validation(model, validation_target, arm, width),
                            distribution=scores, gradient=probe)
        print(f"{args.dataset} s{args.seed} {arm} {time.monotonic() - started:.1f}s", flush=True)
    source.update(updates=args.updates, batch_size=min(args.batch_size, len(target)), steps=steps,
                  arms=records, matmul_precision=torch.get_float32_matmul_precision())
    write_result(args.output, reader, source)


if __name__ == "__main__":
    main()
