# Finite-step theory and graph-reference experiments

Run the following from the repository root with the detector and study dependencies installed.

    python contribution/check_theory.py
    python contribution/gaussian_fit.py 0 runs/gaussian_seed0
    python contribution/frozen_probe.py --help
    python contribution/b_synthetic.py
    python contribution/ugr_runs.py --help

The first command checks the Gaussian spectral formula and constructs examples where a small score perturbation switches the geometry branch. The Gaussian MLP calibration uses CUDA and a fresh output directory. The frozen-checkpoint probe accepts the same input and checkpoint arguments as study/reference.py and measures covariance, decoder, smoothing, and rank sensitivity.

The uncertainty-aware graph reference (UGR) combines support-neighbor and global estimates. The synthetic runner uses settings from protocol.json and writes its results under contribution/results. For supplied graphs, ugr_runs.py separates label-blind scoring and retrospective evaluation. b_ae.py applies the reference to a support-graph autoencoder checkpoint. Its arguments and the graph/label conventions are documented by the command-line help and the public follow-up runners. These are experimental comparators.
