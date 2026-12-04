# FMGAD — finite-step graph references

Research code for *When Better Generation Does Not Improve Detection: Finite-Step Generative References for Graph Anomaly Detection*. FMGAD-H fits a flow to the hidden coordinates of a frozen graph autoencoder. The detector decodes the generated reference, smooths the node scores, and applies the original label-free geometry and polarity rules.

## Reproduce the reported tables on CPU

Run these commands from the repository root with Python 3.11 or later.

```sh
python -m pip install -r reproduction/requirements-cpu.txt
python reproduction/run_reproduction.py --output reproduced
```

This rebuilds 17 CSV tables and their figures from aggregate experiment records. The run also checks 504 retrospective average-precision intervals and 7,288 Gaussian calibration and graph-spectrum records. To run the spectral and synthetic scoring checks with the Python standard library alone, use:

```sh
python -S reproduction/rebuild_reference_theory.py --output reproduced/theory
```

## Run the detector

The [detector guide](detector/README.md) covers the CUDA environment, all 15 frozen dataset configurations, and the AE-only comparison. Prepare the registered graph and evaluation labels using the [dataset instructions](detector/data/SOURCES.md). Then, from the repository root:

```sh
python detector/run.py cora 0 --inputs inputs --check-only
python detector/run.py cora 0 --inputs inputs --output runs/cora/s0
python detector/evaluate.py cora 0 --labels labels/cora.npy --run runs/cora/s0
```

The first command verifies the graph and registered implementation on CPU. Fitting uses CUDA. Training reads the features and edges, and the separate evaluation command reads the labels.

## Research code

- [Reference and residual experiments](study/) implement finite-step sampling, centroid substitution, moment diagnostics, and shared-gradient comparisons.
- [Matched residual ablation](residual_ablation/README.md) defines the six R01 arms, same-budget training, frozen-head checks, and separate label-based evaluation.
- [Spectral, ranking and graph-reference experiments](contribution/README.md) cover the Gaussian oracle, fitted MLP calibration, frozen-checkpoint probes, and the uncertainty-aware graph reference.
- [Context experiments](followup_study/) contain the P0–P3 protocols, synthetic studies, conditional flow, and real-graph training and evaluation.
- [Frozen-model readouts](frozen_readout/) compare direct denoising scores from registered P3 models. Run `python frozen_readout/check_readout.py` for the synthetic posterior and variance checks.
- [Gradient and readout interventions](mechanisms/README.md) provide the R08, R10 and R11 numerical implementations and runnable synthetic checks.
- [CPU reproduction](reproduction/) contains table and figure builders, score-interval checks, and their aggregate inputs.

For the P3 real-graph experiment, first fit the support autoencoder with `followup_study/real.py p1`, then run `followup_study/p3_real.py` with the same graph, seed, assets directory, and output directory. Both scripts accept `--help`. The assets directory must contain `manifest.json`, `inputs/<graph>.npz`, and `fmgad/protocol.json`, plus the registered geometry cache where required. Checkpoint-based experiments require their corresponding graph inputs, weights, and configuration. Protocol and file digests identify the versions used in each experiment.

The released H-only detector derives from [WangYehang02/bet_down](https://github.com/WangYehang02/bet_down). Its [MIT license](detector/LICENSE) is included in the detector directory. The research scripts use repository-relative imports and portable protocol copies. A replay of historical checkpoints needs the source and protocol versions identified by their original receipts.
