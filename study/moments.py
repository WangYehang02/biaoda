"""Separate the learned reference's mean shift, random spread and covariance."""

import torch

from reference import Distribution, Readout, noise_for, parser, sample, setup, write_result


@torch.no_grad()
def main():
    args = parser().parse_args()
    r, joint, h, mu, scale, field, source = setup(args)
    width = h.shape[1]
    z = joint[:, :width].contiguous()
    mu, scale = mu[:, :width], scale[:, :width]
    reader = Readout(r)
    dist = Distribution(z)
    target_center = z.mean(0)
    e = noise_for(joint, 1729)[:, :width].contiguous()
    d = noise_for(z, 77501)
    steps = r["cfg"]["inference"]["sample_steps"]
    f = sample(r, field, e, steps)
    center = f.mean(0)
    spread = f - center
    cov = (spread.T @ spread) / len(f)
    # Frobenius-stable covariance square root. Eigenvalue clipping handles roundoff.
    spectrum, basis = torch.linalg.eigh(cov.double())
    gaussian = (d.double() @ (basis * spectrum.clamp_min(0).sqrt()) @ basis.T).float()
    controls = {
        "target_center": target_center.expand_as(f),
        "flow_center": center.expand_as(f),
        "centered_flow": target_center + spread,
        "flow_diag_gaussian": center + d * spread.square().mean(0).sqrt(),
        "flow_cov_gaussian": center + gaussian,
        "flow": f,
    }
    for name, values in controls.items():
        reader.add(name, (values.double() * scale + mu).float())
    source.update(distribution={name: dist.summary(z) for name, z in controls.items()}, steps=steps)
    write_result(args.output, reader, source)


if __name__ == "__main__":
    main()
