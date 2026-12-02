# Target-geometry regularizer event audit

Audit date: 2026-11-04. This investigation reads the downloaded events and saved
configurations/checkpoints. It does not modify training code or YAMLs and does
not train or score any model.

**Finding: none of the 217 regularized models with inspected events has an
always-zero training hinge.** This comprises 213 ablation models and four
standalone target-geometry runs. Every one has a positive logged training and
validation hinge at least once. Many target-only models have zero training
hinges later, including the latest standalone Upper-EMNIST model.

Files:

- [Every inspected model, its actual saved settings and scalar counts](models.csv).
- [Machine-readable aggregate counts](summary.json).
- [All 200 epochs of the latest standalone regularized model](latest_run_epochs.csv).
- [Latest-model geometry, hinge and multiplier plot](latest_run.png).

`models.csv` contains 223 rows: the 217 regularized models above, five ablation
ordinary-LoRA baselines, and the matching standalone ordinary-LoRA baseline.
Baselines have no regularizer tag; absence is not classified as a zero penalty.
Empty or scoring-only event files were included in discovery. No regularizer
tag has duplicated epoch steps across its event files.

## Which models were inspected

Folder names, not the current editable sweep YAML, define the groups below.
Each ablation model's own `config.yaml` supplies its settings. Standalone
settings come from the config embedded in `checkpoints/best.pt`.

All regularized models use the same MNIST source checkpoint:
`runs/vae_mnist_lr_0.001_29_jul_1606_B_beta_1.7_LD_16/checkpoints/best.pt`.
Shared settings are seed=42, Adam, VAE batch=128, Bernoulli likelihood,
beta=1.7, latent dimension=16, LoRA rank=8/alpha=4, source calibration batches=128,
geometry validation batches=64 and input-energy floor=1e-12. The learning rates
below are initial model learning rates; the saved plateau schedulers can reduce
them later. Dual learning rate is a separate setting.

### MNIST to EMNIST Letters

Root: `ablations/vae_mnist_emnist_target_geometry/models/`.
The saved target is registered `emnist`: the ten selected digit-like letter
classes from EMNIST Letters, with merged case, rather than Upper-EMNIST ByClass.

- **54 full and 54 target-only models**, each covering the complete Cartesian grid
  eta={1,10,100,1000,10000,100000}, B={32,64,128}, dual LR={0.001,0.01,0.1}.
- One source-only control: eta=100, B=64, dual LR=0.01.
- One ordinary-LoRA baseline.
- Initial model LR=0.001, clipping absent/disabled, 160 logged epochs for every model.
  Scheduler starts after epoch 50, with patience=15.

### MNIST to 45-degree rotated MNIST

Root: `ablations/vae_mnist_target_geometry/models/`.
The saved target is `rotated_mnist`, type=`rotation`, intensity=45 degrees.

- **72 full models** covering eta={1,10,100,1000,10000,100000},
  B={32,64,128,256}, dual LR={0.001,0.01,0.1}.
- **Only one downloaded target-only model**, eta=100, B=64, dual LR=0.01:
  `target_geometry_target_only_seed_42_eta_100_B_64_b05d52586a`.
- One source-only control with the same eta/B/dual LR, and one ordinary-LoRA baseline.
- Initial model LR=0.001, clipping absent/disabled, 160 logged epochs for every model.
  Scheduler starts after epoch 50, with patience=15.

The current runner supports a paired target-only sweep, but the downloaded
rotated-MNIST events contain the older single target-only control. This audit
does not claim to have examined a complete target-only sweep for this dataset.

### MNIST to Upper-EMNIST, unclipped

Root: `ablations/vae_mnist_upper_emnist_target_geometry/models/`.
The saved target is registered `upper_emnist`: uppercase B,G,I,L,O,Q,S,T,Y,Z
from EMNIST ByClass. This folder contains two separate training cohorts:

| Cohort | Models with events | Saved configuration | Available epochs |
| --- | --- | --- | --- |
| Initial LR=0.001 | 7 full, 7 target-only, 1 baseline | 200 epochs; clipping explicitly disabled; scheduler start=100, patience=20 | Full: 16–200; target-only: 12–200; baseline: 200 |
| Initial LR=0.01 | 7 full, 6 target-only, 1 baseline | 160 epochs; clipping absent; scheduler start=50, patience=15 | Regularized models: 9; baseline: 16 |

The newer LR=0.001 cohort has, in **each** view, eta=10 crossed with
B={32,64} and dual LR={0.001,0.01,0.1}, plus eta=100/B=32/dual LR=0.001.
Some of these runs have only partial downloaded logs. The older LR=0.01
cohort is an incomplete subset with eta={10,100}, B={32,64}, dual LR={0.01,0.1};
the per-model manifest records the exact combinations, without implying a full grid.

There are 47 additional config directories in this root without downloaded
events. They were not classified as having zero regularizer loss. No source-only
Upper-EMNIST control has downloaded events in this root.

### MNIST to Upper-EMNIST, clipped

Root: `ablations/vae_mnist_upper_emnist_target_geometry_clipped/models/`.
Initial model LR=0.01, clipping enabled at global norm 100, planned epochs=160,
eta=10 and B=32 for the downloaded regularized models:

- Full, dual LR=0.001: `..._5fa4911ae7`, logged through epoch 153.
- Full, dual LR=0.01: `..._0662f90441`, logged through epoch 41 before the
  separately diagnosed epoch-42 backward failure.
- Target-only, dual LR=0.001: `..._65373f60ae`, logged through epoch 149.
- Ordinary LoRA: `..._9ee7ca8f88`, logged through epoch 160.

There are 46 additional config directories without downloaded events. They
provide no evidence about whether the penalty was zero. No source-only control
has downloaded events in this root.

## Positive logged hinge values

Each cell below counts positive values over **all observed epochs in that
row**, not just the final checkpoint. All logged hinge values are finite.

| Folder/cohort | View | Models | Positive training epochs | Positive validation epochs |
| --- | --- | ---: | ---: | ---: |
| EMNIST Letters, LR=.001 | Full | 54 | 8640 / 8640 | 8640 / 8640 |
| EMNIST Letters, LR=.001 | Target-only | 54 | 5398 / 8640 | 7844 / 8640 |
| EMNIST Letters, LR=.001 | Source-only | 1 | 160 / 160 | 160 / 160 |
| Rotated MNIST, LR=.001 | Full | 72 | 7604 / 11520 | 11181 / 11520 |
| Rotated MNIST, LR=.001 | Target-only | 1 | 36 / 160 | 160 / 160 |
| Rotated MNIST, LR=.001 | Source-only | 1 | 47 / 160 | 160 / 160 |
| Upper-EMNIST, LR=.001, unclipped | Full | 7 | 1038 / 1038 | 1038 / 1038 |
| Upper-EMNIST, LR=.001, unclipped | Target-only | 7 | 275 / 921 | 765 / 921 |
| Upper-EMNIST, LR=.01, unclipped | Full | 7 | 63 / 63 | 63 / 63 |
| Upper-EMNIST, LR=.01, unclipped | Target-only | 6 | 48 / 54 | 54 / 54 |
| Upper-EMNIST, LR=.01, clipped | Full | 2 | 194 / 194 | 194 / 194 |
| Upper-EMNIST, LR=.01, clipped | Target-only | 1 | 100 / 149 | 149 / 149 |

Every individual model in these rows has at least one positive training and
validation value. In particular, all observed full-view Upper-EMNIST models
have a positive hinge at **every** logged epoch.

The full-view constraint includes the frozen source-decoder chart. For example,
the LR=.001, eta=10, B=64, dual LR=.01 full model `624940b317` ends with training
target distortion=0.034257, below c_s=0.041664, but source-chart distortion=0.171904.
Its training hinge is consequently 0.130240. A target-only model does not include
that source-chart condition, so its hinge can be zero with similar target distortion.

## The latest standalone regularized MNIST-source run

Directory under `runs/vae_mnist_lr_0.001_29_jul_1606_B_beta_1.7_LD_16/`:

`REG_adapt_vae_mnist_upper_emnist_finetuned_on_upper_emnist_04_nov_1022_target_geometry_target_only_eta_100.0_B_64_rank_8_alpha_4`

The embedded checkpoint config confirms **target-only**, eta=100, B=64,
dual LR=0.01, initial model LR=0.001, clipping **disabled**, 200 epochs,
plateau scheduler start=100/patience=20. Both best and last regularizer
sidecars agree that the view is target-only; both end with dual fraction zero.

It is **not always zero**:

| Logged quantity | Positive epochs | Zero epochs | Maximum |
| --- | ---: | ---: | ---: |
| `regularizer/train` | 6 / 200: exactly epochs 1–6 | 194 / 200: epochs 7–200 | 0.05717208 |
| `regularizer/validation` | 41 / 200; last positive at epoch 122 | 159 / 200 | 0.02732169 |
| `dual_multiplier/train` | 64 / 200; last positive at epoch 186 | 136 / 200 | 53.19663 |

The earlier standalone Upper-EMNIST run `..._03_nov_1745_...` also was not
always zero: positive training/validation hinges at 18/160 and 97/160 epochs,
respectively. That run used initial LR=.01 with clipping enabled and eta=100/B=64.
The two standalone EMNIST Letters runs on November 3 also have nonzero penalties;
their exact rows and checkpoint config origins are in the manifest.

![Latest standalone geometry, hinge and dual multiplier](latest_run.png)

### Why the hinge becomes zero

The logged `regularizer` is the **unweighted epoch-level hinge**:

```
R = max(mean_worst_distortion - source_tolerance, 0)
```

For training, the mean is over a changing-model training trajectory. For
validation, the mean is over the fixed current model and geometry bank. Eta is
not included in this scalar; the reported epoch loss adds `eta * R`.

At the end of the latest run, the measured source tolerance is 0.0416640741,
training target distortion is 0.0345582254, and validation target distortion is
0.0390255973. Both lie below the tolerance, so both hinges are correctly zero.
The raw distortion itself is **not** zero. No extra tolerance inflation is involved.

There is also an important distinction from the optimization step. Backward uses:

```
VAE_loss + lambda * (batch_distortion - source_tolerance)
```

Lambda is a carried, projected dual variable. A zero logged epoch hinge does
not force it to zero immediately. At epoch 7 the training hinge is zero but
lambda=52.79074; at epoch 20 both logged hinges are zero but lambda=23.24887.
Thus a nonzero geometric gradient coefficient can persist while the logged
hinge is zero. Individual violating batches can also increase lambda despite
a negative epoch-average violation. Endpoint lambdas are not per-batch averages;
the events cannot establish the exact number of minibatches with nonzero
regularizer gradients, or prove inactivity in every batch of an epoch ending
with lambda=0.

Across all inspected regularized runs, **64,504** logged train/validation hinge
values match `max(logged_constraint_violation, 0)` **exactly**. Comparing against
the separately rounded logged distortion minus tolerance has maximum absolute
error 2.24e-8. No logging/formula inconsistency was found.

## Do apparent metric improvements require a nonzero final hinge?

No. Early geometric pressure changes the optimization trajectory, and the
resulting parameters can retain that effect after the constraint becomes
feasible. In this implementation, positive lambda can additionally continue
applying geometric pressure even when the reported epoch hinge is zero.
The events support those mechanisms, but do not establish a statistical causal
benefit from one selected model/seed.

Two cached ablation selections illustrate that a low final training hinge is
compatible with earlier nonzero regularization:

| Cached selection | Parameters | Positive training / validation hinge epochs | Test target MSE reduction vs LoRA | Test FID reduction vs LoRA |
| --- | --- | --- | ---: | ---: |
| EMNIST target-only `cb7e74907c` | eta=1000, B=32, dual LR=.001, model LR=.001 | 46/160; 152/160 | 6.12% | 5.52% |
| Rotated-MNIST full `62029dfc7d` | eta=1000, B=64, dual LR=.001, model LR=.001 | 43/160; 160/160 | 7.32% | 13.65% |

These are the exact model IDs recorded in the saved selections, with scores
read from their corresponding cached metrics; they are not the latest standalone
Upper-EMNIST configuration. No scored Upper-EMNIST ablation `metrics.csv` is
present in either downloaded Upper-EMNIST root, so its test MSE/FID gains cannot
be verified from the files available here.

There is a matching standalone ordinary-LoRA run:
`adapt_vae_mnist_upper_emnist_finetuned_on_upper_emnist_04_nov_1209_rank_8_alpha_4`.
Its embedded config differs from the latest regularized run only in
`lora.regularizer`; the source, seed, optimizer settings, data split, LoRA,
epochs, initial LR, scheduler settings and disabled clipping match.
The scheduler's realized LR history is nevertheless slightly different: its
last drop to 0.000125 occurs at epoch 185 for the regularized model and epoch
183 for ordinary LoRA, following their different validation histories.

| Standalone metric | Regularized | Ordinary LoRA |
| --- | ---: | ---: |
| Best total validation loss, checkpoint precision | 148.790694 | 148.788362 |
| Final total validation loss, event precision | 148.858673 | 148.872025 |
| Final validation reconstruction loss | 120.662674 | 120.715721 |
| Final training reconstruction loss | 119.672478 | 119.699303 |

The reconstruction values are **Bernoulli reconstruction loss**, not image
MSE or FID. The regularized model is slightly better on those final
reconstruction values, while the ordinary baseline is slightly better on best
total validation loss. There is no evidence here for a large universal gain,
and no basis for treating the latest model as never regularized.
