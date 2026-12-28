# Nanocolumn-inspired stochastic synapses

[简体中文](README.zh-CN.md) · [Report (PDF, Chinese)](report.pdf) · [Model](experiment.py) · [Per-seed summary](results/summary.json) · [Displacement experiment](misalignment_ablation.py)

What can a neural network learn by moving receptor clusters within each connection? This PyTorch experiment gives every input connection three release sites and a fixed total receptor mass. The model learns where to place three equal clusters. A matched control keeps positions fixed and learns how to divide the same mass.

Under uniform training and testing, learning positions reached **94.40%** on Digits, **2.58 percentage points** above learning the allocation. Learning each site's response independently reached **95.29%**. The distinction becomes much larger when the release distribution changes.

![Release probability sweeps for skewed and uniform training, with three matched models](overview.png)

**Reading the curves** · The horizontal axis is the first release site's probability. The second stays at 0.1 and the third receives the remaining probability. Both panels show the same test sweep. The equal-probability test in the table is a separate condition.

## What moved?

Each input-to-hidden connection has a fixed sign and three possible responses. In the position model (`nano`), the response to a site is the average of three Gaussian kernels evaluated at its distances from the clusters. A forward pass samples one site per example and connection.

| First-layer model | What training can change | Trainable parameters in network |
| --- | --- | ---: |
| `nano` | Three cluster positions, equal mass | 9,754 |
| `budget` | Allocation across three fixed positions, unit total mass | 9,754 |
| `independent` | Three response amplitudes without the common geometry | 9,754 |
| `fixed` | First-layer bias and downstream readout only | 538 |

The first three share signs, initial responses, data order and release draws. Learning rates were selected by validation cross-entropy. All coordinates are dimensionless.

## A stress test for distribution shift

Mean test accuracy (%) across five training seeds, using 16 release draws per test condition and seed.

| Train | Model | Same distribution | Uniform test | Test (0.1, 0.1, 0.8) |
| --- | --- | ---: | ---: | ---: |
| (0.8, 0.1, 0.1) | Positions | 94.69 | 83.77 | 18.29 |
| (0.8, 0.1, 0.1) | Allocation | 94.24 | 78.94 | 19.47 |
| (0.8, 0.1, 0.1) | Independent | 95.36 | 94.47 | 92.75 |
| Uniform | Positions | 94.40 | 94.40 | 93.17 |
| Uniform | Allocation | 91.82 | 91.82 | 88.10 |
| Uniform | Independent | 95.29 | 95.29 | 95.13 |

The position model was particularly sensitive to a reversal after skewed training. With equal exposure to all sites during training, the same test distribution yielded 93.17%. All runs use a single [fixed split](results/split.json) of 800 training, 300 validation and 450 test images. Seeds measure training variability on this split.

[Skewed training](results/final_results.json) · [Allocation control](results/final_budget_results.json) · [Uniform training](results/balanced_results.json)

## Reproduce

Python 3.12, CPU. The dataset comes with scikit-learn. Check the saved results and rebuild the plot with

```bash
python verify.py
python -m pip install -r requirements.txt
python -m unittest -v
python plot.py
```

For a full run, execute these stages in order. Training writes to `runs/`. If you skip both validation stages on a clean checkout, training uses the [saved learning rates](results/validation_selected.json).

```bash
python experiment.py --stage validation
python experiment.py --stage validation_budget
python experiment.py --stage final
python experiment.py --stage final_budget
python experiment.py --stage balanced
python misalignment_ablation.py
python verify.py --rerun
```

The [displacement check](results/misalignment_results.json) shifts all three clusters of a connection together, with an independently drawn sign for each connection. It checks the zero-shift score before interpreting nonzero shifts. It uses the new checkpoints under `runs/data/`. The archived JSON files omit long coordinate vectors and retain per-seed scores, trajectories and probability sweeps. Checkpoints stay local.

## Background

The geometric analogy follows [Tang et al. (2016)](https://doi.org/10.1038/nature19058) and [Ramsey et al. (2021)](https://doi.org/10.1126/sciadv.abf3126). The experiment evaluates a computational representation on handwritten digits. It makes no claim about the physical scale of receptor motion.

The other two studies examine [which weights to slow down](https://github.com/chu1xi/er-plasticity) and [how long to defer an update](https://github.com/chu1xi/time-dg).
