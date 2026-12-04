# Reference and readout interventions

From the repository root, run the synthetic checks with fresh output names. R08 uses PyTorch, and the readout checks use NumPy and SciPy.

    python mechanisms/round08/check_gradient_intervention.py --device cpu --output r08-check.json
    python mechanisms/round10/check_pair_head_core.py --output r10-check.json
    python mechanisms/round11/check_cube_head_core.py --output r11-check.json

The R08 core computes three auxiliary-gradient interventions at matching model states. Its check uses the release MLP and the residual diagnostic's hidden and auxiliary blocks. R10 compares raw scores and exchanged head states. R11 resolves the degree and feature coefficients in the eight stored-score combinations. Each check uses synthetic inputs and writes a local numerical report.
