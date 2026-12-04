"""Frozen target-space probes, with finite-noise moment separation."""
import numpy as np
import torch


def posterior_from_y(y, at, mean, covariance):
    identity = torch.eye(covariance.shape[-1], dtype=covariance.dtype, device=covariance.device)
    system = (at * at) * covariance + ((1-at)**2) * identity
    solution = torch.linalg.solve(system, (y-at*mean).unsqueeze(-1))
    return mean + at*(covariance @ solution).squeeze(-1)


def predict_flow(model, context):
    def predict(z, e, at, sl):
        y = at*z + (1-at)*e
        t = y.new_full((len(z),1),at)
        return y + (1-at)*model(y,t,context[sl])
    return predict


def predict_gaussian(mean, scale, correlation):
    def predict(z, e, at, sl):
        s = scale[sl]
        covariance = s.unsqueeze(-1)*correlation*s.unsqueeze(-2)
        y = at*z.to(s.dtype)+(1-at)*e.to(s.dtype)
        return posterior_from_y(y,at,mean[sl],covariance)
    return predict


def predict_mlp(mean):
    return lambda z, e, at, sl: mean[sl]


@torch.no_grad()
def aggregate(predict, z, noise, times, batch):
    n, width = z.shape
    assert noise.ndim==3 and tuple(noise.shape[1:])==tuple(z.shape) and len(times)>0
    m = len(noise)
    point = np.empty((len(times), m, n), np.float64)
    bias = np.empty((len(times), n), np.float64)
    var = np.empty_like(bias)
    bias_direction = np.empty((len(times), n, width), np.float32)
    error = 0.
    for ti, at in enumerate(times):
        for offset in range(0,n,batch):
            sl = slice(offset,min(n,offset+batch))
            x = z[sl]
            pred = torch.stack([predict(x,draw[sl],at,sl) for draw in noise]).double()
            avg = pred.mean(0)
            diff = x.double()-avg
            b = diff.square().mean(-1)
            v = (pred-avg).square().mean(dim=(0,2))
            energies = (x.double()-pred).square().mean(-1)
            error = max(error,float((energies.mean(0)-b-v).abs().max().item()))
            bias[ti,sl] = b.cpu().numpy()
            var[ti,sl] = v.cpu().numpy()
            point[ti,:,sl] = energies.cpu().numpy()
            bias_direction[ti,sl] = diff.cpu().numpy()
    score = point.mean((0,1))
    assert np.isfinite(point).all() and np.isfinite(bias_direction).all()
    np.testing.assert_allclose(score,(bias+var).mean(0),rtol=1e-11,atol=1e-12)
    return dict(direct=score, t_noise_mse=point, bias_mse=bias, noise_variance=var,
                mean_prediction_error=bias_direction), error
