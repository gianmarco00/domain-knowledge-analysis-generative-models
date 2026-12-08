# Domain Knowledge Analysis for Generative Models

## EMNIST subset for MNIST transfer

Use `utils.create_dataset(config, "emnist", train=True)` or set
`dataset.name: emnist` for the existing training, testing and scoring loaders.
This selects **B, G, I, L, O, Q, S, T, Y, Z** from the
[EMNIST Letters split](https://www.nist.gov/itl/products-and-services/emnist-dataset),
which combines uppercase and lowercase handwriting. The selection favors
digit-like loops and strokes; resemblance depends on handwriting style.
Labels `0–9` follow that alphabetical order and identify letters, not digits.
Images are upright, unmirrored `float32` tensors of shape `[1, 28, 28]` in
`[0, 1]`, with the same optional continuous Bernoulli dequantization as MNIST.

The subset contains 48,000 training-pool images (4,800 per letter) and 8,000
official test images (800 per letter). The default seeded 80/20 split yields
38,400 training and 9,600 validation examples. The first load downloads the
full official EMNIST archive through torchvision; subsequent loads reuse it.
Open [the visualization notebook](notebooks/visualize_emnist_dataset.ipynb)
for class counts, multiple samples per letter, and a MNIST comparison.

For uppercase letters only, select `upper_emnist`. It keeps the same ten
letters from EMNIST **ByClass**, where uppercase and lowercase have separate
labels, and excludes all lowercase and digit classes. This larger source split
provides 89,033 training-pool images and 14,868 official test images. The default
80/20 split yields **71,226 training**, **17,807 validation**, and **14,868 test**
images. The class counts are unequal; all selected samples are retained.
In the visualization notebook, set `DATASET = "upper_emnist"` or
`DATASET = "emnist"` and run all cells to switch between uppercase and mixed case.

[The uppercase LoRA YAML](config/lora_vae_mnist_upper_emnist.yaml) adapts the
same MNIST source model to `upper_emnist`. It copies the current mixed-case
EMNIST YAML's model, training and target-geometry regularizer settings. Run it
from the repository root:

```bash
./.venv/bin/python -c 'from domain_knowledge_analysis.experiments import Experiment; Experiment("config/lora_vae_mnist_upper_emnist.yaml").score_adaptation()'
```

For MNIST-to-EMNIST LoRA, keep the top-level `dataset.name: mnist` as the
source and select the target in the existing LoRA block:

```yaml
lora:
  transformed_dataset:
    name: emnist
    train_split: 0.8
    shape: [1, 28, 28]
```

[The EMNIST LoRA configuration](config/lora_vae_mnist_emnist.yaml) provides a
complete example with the same source checkpoint, architecture and LoRA settings
as `lora_vae_mnist.yaml`, and the `target_geometry` regularizer settings from
`lora_vae_mnist_target_geometry.yaml`. Registered dataset names select the
dataset directly for target training, validation, test scoring and FID. Old
`type`/`intensity` fields are ignored when a registered dataset is selected, so
changing the target name to `emnist` cannot accidentally rotate MNIST or EMNIST.
Target split settings apply without changing the source dataset or anchors.

Existing transformed targets retain their configured transformation and cache:

```yaml
lora:
  transformed_dataset:
    name: rotated_mnist
    type: rotation
    intensity: 45.0
```

Run the MNIST-to-EMNIST target-geometry ablation from the repository root:

```bash
./.venv/bin/python scripts/run_ablation.py config/ablation_vae_mnist_emnist_target_geometry.yaml
```

It reuses the saved rotated-MNIST study's sweep: seed 42; eta values 1, 10,
100, 1,000, 10,000 and 100,000; geometry batch sizes 32, 64, 128 and 256;
and dual learning rates 0.001, 0.01 and 0.1. Including ordinary LoRA and both
one-view controls, this creates 75 runs with eight parallel workers. Results
are saved under `ablations/vae_mnist_emnist_target_geometry`.

## Target geometry regularizer

The new, separate `target_geometry` regularizer uses real target batches and a
frozen source decoder with a measured source tolerance. See
[the objective, parameter guide and run commands](docs/target_geometry.md).
MNIST and ellipse base LoRA configs and ablation configs use the suffix
`_target_geometry.yaml`; each sweep includes ordinary LoRA, both one-view
controls and three seeds. Existing regularizers and configs are unchanged.

## LoRA Gram regularizer

In a LoRA YAML configuration, set the output Gram regularizer's trace normalization as follows:

```yaml
lora:
  regularizer:
    mode: output_gram
    trace_normalization: false
```

The default is `true`, including when the option is absent. Setting it to `false` compares the source and adapted Gram matrices without dividing each matrix by its trace, so the loss also reflects the magnitude of the responses. The input RMS scaling and averaging over output dimensions still apply. This can change the loss scale, so `eta` may need retuning. The option applies only to `output_gram`; `encoder_gram` already uses Gram matrices without trace normalization.

### Joint transformation fingerprint

Use `joint_gram` to compare responses across anchors as well as transformations:

```yaml
lora:
  regularizer:
    mode: joint_gram
    fingerprint_map: reconstruction  # or fixed_decoder
    anchor_batch_size: 10
    eta: 1000.0  # example only; tune for this loss
    # Keep the existing num_anchor_points and transformations settings.
```

For a batch of B anchors and M transformations, each response is divided by its fixed, source-input RMS scale, then the B × M response vectors are stacked as rows of X. The loss is the **sum** of squared entries of `X Xᵀ / trace(X Xᵀ) - X₀ X₀ᵀ / trace(X₀ X₀ᵀ)`. The source responses are cached with adapters disabled. The normalization is shared by the entire batch, not per anchor, and is always enabled in this mode regardless of `trace_normalization`. A trace floor of `1e-12` avoids division by zero; source anchor batches with energy at or below that floor are rejected during calibration, so a collapsed adapted response cannot have zero loss against them. This summed loss has a different scale from the per-entry mean in `output_gram`; tune `eta` independently.

`fingerprint_map: reconstruction` (the default) probes the full adapted encoder–decoder reconstruction map. `fixed_decoder` instead caches the source encoder's latent means for each original and transformed anchor, then evaluates both source and adapted decoders at those same fixed latent points. In that setting the penalty directly reaches the decoder, not the adapted encoder; it requires trainable decoder adapters to affect the LoRA update. It probes source-posterior locations and does not establish coverage of the full generation prior. The same `fingerprint_map` option also works with `output_gram`, enabling local-versus-joint comparisons on either map.

Joint batches contain `min(anchor_batch_size, num_anchor_points)` distinct anchors and must contain at least two. The sampler reshuffles rather than using a shorter final batch. With B anchors, M transformations, and D output values, the cached source responses require O(NMD) storage and each joint Gram has (BM)² entries and costs O((BM)²D) arithmetic. Larger batches increase coverage but also this cost. The mode constrains observed responses; improved target quality and global behavior between probe locations require empirical evaluation.

## Ablation FID

Run `python scripts/run_ablation.py` to train or reuse the ablation models and evaluate them. During training, the overall bar counts completed models (including reused checkpoints), and each worker has its own epoch bar. Detailed output is saved in each model directory as `training.log`. Ctrl+C stops the parallel workers. On a later run, models without both `best.pt` and the final `last.pt` are retrained from the source checkpoint; completed models are reused. The results include `test_target_fid` in `results/metrics.csv` and a plot in `figures/figure_9_target_fid.png`. Existing saved metrics are reused, and missing FID values are calculated from the saved checkpoints. The FID plot uses color for M and displays the selected model’s transformation strength s; ordinary LoRA and source-loss LoRA are shown separately.

FID compares generated images from each adapted decoder with the entire held-out rotated MNIST test set. It generates the same number of images as test examples, using the same prior latent samples for every model (`fid_seed` in the ablation config). Images are copied to three channels, and TorchMetrics resizes both sets to 299 × 299 for its standard 2048-feature Inception network. The network's weights are downloaded on first use. Inception runs in float32 on CUDA when available, with TF32 disabled; feature statistics and the FID calculation use float64. On Apple MPS, the decoder runs on MPS but FID runs on CPU. These float32 Inception scores can differ slightly from earlier scores calculated with float64 Inception.

The FID batch size is set separately as `fid_batch_size` (default 512). Reduce it if the GPU runs out of memory; the peak depends on available memory and CUDA libraries. CPU threads can be tuned for the entire run with `OMP_NUM_THREADS`, for example `OMP_NUM_THREADS=4 python scripts/run_ablation.py`. The Inception network and real-image statistics are reused across models, and real statistics are saved in `results/fid_reference` for later runs. The cache identifies the test images, weights, evaluation settings, FID-related code and library versions; changes to plots alone do not invalidate FID scores. Scores saved by the immediately preceding package-wide cache scheme remain reusable when their checkpoint and FID settings match. Saved scores also track the model checkpoint and FID seed. Older results without checkpoint fingerprints are reevaluated to ensure they match the current checkpoints.

Figures 1–4 express each model’s signed test reconstruction MSE change as a percentage of ordinary LoRA’s change for the same seed. Target gain is 100 × (source VAE target MSE − model target MSE) / (source VAE target MSE − ordinary LoRA target MSE). Source degradation is 100 × (model source MSE − source VAE source MSE) / (ordinary LoRA source MSE − source VAE source MSE). Ordinary LoRA therefore equals 100% for each metric when its change is nonzero. A zero denominator makes the percentage undefined, so the corresponding point is omitted. Negative reference changes reverse the direction of the percentage scale. The CSV and model selection retain the original absolute MSE differences.

Figure 1 has a pair of plots for each transformation strength. Figures 2 and 9 show the selected best-overall model’s strength, and figure 3 shows its regularization weight. If no best-overall model is eligible, they use the FID-eligible best-target-gain fallback and say so in their titles. Lines connect comparable runs within each seed; FID points are not connected.

An optional `ablation.local_sweep` defines an additional Cartesian grid of `eta_values`, `m_values`, and `s_values` for every configured seed. For example, the ellipse configuration compares η = 1, 5, 10, 20, 50, 100; M = 3, 5, 7, 10; and s = 0.75. Figure 10, `figures/figure_10_local_parameter_sweep.png`, shows one row of target MSE, source MSE, and target FID improvement plots per s. Each percentage is `100 × (ordinary LoRA score − regularized LoRA score) / ordinary LoRA score`, using test scores and the ordinary LoRA model for the same seed. Above zero means an improvement; a zero baseline makes the percentage undefined. Lines connect the same M and seed across η. Local-sweep models also participate in the other ablation plots and model selection.

The sweep uses the same model identities as the main grid. Overlapping runs reuse their existing completed checkpoints and compatible saved metrics and FIDs; only missing or invalidated results are computed. A changed training configuration still produces a different model identity. As a compatibility exception, an omitted `trace_normalization` and an explicit `true` both use the same default behavior, so either can reuse an existing completed run from the other form. Explicit `false` remains a different experiment.

Inception was trained on natural images, so these FID values are best interpreted as a relative comparison within this study rather than a definitive measure of image quality.

### Best-model selection

Automatic selection first excludes regularized models whose **test** target FID exceeds `max_fid_increase_fraction` above ordinary LoRA's FID for the same seed. The default is `0.12`: an ordinary LoRA FID of 20 permits FID values up to and including 22.4. Among the remaining models, best overall retains the existing validation target-gain requirement and minimizes validation source degradation. Best-target-gain and best-source-degradation summaries also use FID-eligible models. If none meets both rules, the FID-eligible best-target-gain model is used as a fallback. If none meets the FID limit, no model is selected: figures 2, 3, and 5–9 are not regenerated, and files from earlier runs may still be present. `results/best_models.yaml` records the thresholds, eligibility counts, and the actual selection.

You can choose a specific regularized model in the ablation YAML:

```yaml
ablation:
  max_fid_increase_fraction: 0.12
  best_model: {eta: 1000.0, m: 10, s: 0.1, seed: 42}
```

Set `best_model: null` for automatic selection. The override selects the specified existing run even when it fails the automatic FID or gain rules; the output records it as manual. `eta`, `m`, and `s` are required. Add `seed`, `mode`, `subset`, or `model_id` when needed to identify exactly one run; missing or ambiguous matches stop the run before model training. The filtered plots and qualitative figures use the manual model.

The FID criterion uses held-out test images, so choosing a model with it makes the test set part of model selection. Use a separate final evaluation set if an unbiased final test is needed.

### Repeat selected configurations across tasks and seeds

Use the [selected MNIST transfer YAML](config/ablation_vae_mnist_selected_seeds.yaml)
to repeat nine saved configurations and one vanilla LoRA benchmark per task
on seeds 17 and 73. Each entry identifies a scored model by its study directory
and model ID. The runner reads its saved training YAML and changes only the seed
and run directory. All tasks use the same FID seed.

```bash
./.venv/bin/python scripts/run_selected_ablation.py config/ablation_vae_mnist_selected_seeds.yaml --plan
./.venv/bin/python scripts/run_selected_ablation.py config/ablation_vae_mnist_selected_seeds.yaml
```

The runner reuses completed checkpoints and matching local scores when restarted.
The output directory contains `results/metrics.csv` with individual seed scores
and their origins, `results/summary.csv` with numeric means and sample standard
deviations, and `results/summary.png` with one row per configuration and vanilla
LoRA benchmark. The summary combines the two new runs with the recorded
seed-42 scores. It uses the seed-42 vanilla result from each task's target geometry
study. MSE is stored in its original units in both CSVs and displayed in
units of 10⁻³ in the PNG.

On Thor, run from the synced repository root inside the CUDA environment used
for the earlier ablations. `--plan` reads the tracked seed-42 metrics and model
YAMLs. Those old adapted checkpoints can stay on the machine where they were
trained. The new runs use the pretrained MNIST checkpoint recorded in the model
YAMLs and Thor's existing datasets.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg OMP_NUM_THREADS=4
python -c 'import torch; from torchmetrics.image.fid import FrechetInceptionDistance; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0))'
python scripts/run_selected_ablation.py config/ablation_vae_mnist_selected_seeds.yaml --plan
mkdir -p ablations/vae_mnist_selected_seeds
set -o pipefail
python -u scripts/run_selected_ablation.py config/ablation_vae_mnist_selected_seeds.yaml \
  2>&1 | tee -a ablations/vae_mnist_selected_seeds/run.log
```

## Lines datasets

To compare source images and training transformations, open `notebooks/visualize_transformed_dataset.ipynb` and set `DATASET` to `"mnist"`, `"lines_dataset"`, or `"vertical_lines_dataset"` in the settings cell. The same dataset choices are available in `notebooks/visualize_regularizer_strength.ipynb`; it reports any transformations that do not change the selected anchors and skips them during calibration.

Open `notebooks/visualize_lines_dataset.ipynb` to see the horizontal (`lines_dataset`) and vertical (`vertical_lines_dataset`) datasets. Each image is binary and 28 × 28 pixels, with a line 16–24 pixels long at a randomly sampled position. The underlying line angle is sampled uniformly from −7° to +7° around its orientation. Horizontal lines have a nominal thickness of 1–2 pixels and vertical lines 4–5 pixels. Pixel rounding produces small steps along tilted lines; adjacent steps are connected and line endpoints are kept clear.

The generator creates 5,000 training-pool images and 1,000 separate test draws per orientation. With the default 80/20 split, that gives 4,000 training and 1,000 validation examples. The draws and split are reproducible from `seed`. Some pixel patterns repeat within and across splits because the space of binary lines is small; the test set measures performance on new draws, not exclusively unseen pixel patterns.

### Train the lines source model and run the ablation

From the repository root, train the source VAE on horizontal lines:

```bash
./.venv/bin/python -c 'from domain_knowledge_analysis.experiments import Experiment; Experiment("config/vae_lines.yaml")'
```

This trains without running the scoring script and saves the best validation checkpoint under the `paths.run_dir` configured in `config/vae_lines.yaml`. Inspect the `Images/Fixed Latents`, `Images/Random Latents`, and `Images/Reconstructed Images` panels before committing to the full ablation:

```bash
./.venv/bin/tensorboard --logdir runs
```

Then run the lines ablation:

```bash
./.venv/bin/python scripts/run_ablation.py config/ablation_vae_lines.yaml
```

`config/lora_vae_lines.yaml` defines the source checkpoint and the 90° rotated horizontal target; that target keeps the horizontal lines' original thickness and is different from `vertical_lines_dataset`. Update `pretrained_model` in that file if you want to use a different source checkpoint. To train a single ordinary LoRA model, set `lora.regularizer` to `null`; restore the regularizer settings before running the ablation. The current ablation grid contains 36 regularized models and two baselines. It excludes contrast, gamma correction, binarization, and sharpening because they do not change the binary source images. The FID calculation uses the same Inception-based procedure as the MNIST ablation, requires pretrained weights on first use, and can be slow on CPU. Interpret FID cautiously for these simple images, especially with only 1,000 test examples.

The source run directory is fixed: retraining overwrites its checkpoints. Ablation results are reused by configuration and checkpoint path, not checkpoint contents, so choose a new `ablation.output_dir` before rerunning the study with a different source checkpoint at the same path. The model and training settings are a starting point; check generated samples as well as reconstruction quality before proceeding.

## Ellipsis dataset

`ellipsis_dataset` contains 28 × 28 grayscale ellipses with varying position, size, tilt, and thickness. Outer dimensions range from 10 × 5 to 22 × 11 pixels, with the same proportions. The slope is sampled uniformly from −5% to +5% (approximately −2.86° to +2.86°). Thickness ranges from 0.8 to 6 pixels; when it reaches the ellipse's vertical radius, the hole closes and the ellipse is filled. Every ellipse fits inside the image with a one-pixel margin. The outlines are drawn on a finer grid and averaged to produce smooth grayscale edges. The generator provides 5,000 training-pool images and 1,000 separately generated test images; the existing `train_split` divides the training pool. Some pixel patterns can repeat across splits.

Open `notebooks/visualize_ellipsis_dataset.ipynb` to see examples. In `notebooks/visualize_regularizer_strength.ipynb` or `notebooks/visualize_transformed_dataset.ipynb`, set `DATASET = "ellipsis_dataset"` to inspect its transformations.

To train the VAE on ellipses, run:

```bash
./.venv/bin/python -c 'from domain_knowledge_analysis.experiments import Experiment; Experiment("config/vae_ellipsis.yaml")'
```

The best checkpoint is saved at `runs/vae_ellipsis_source/checkpoints/best.pt`. After training, adapt it to 90-degree rotated ellipses with:

```bash
./.venv/bin/python -c 'from domain_knowledge_analysis.experiments import Experiment; Experiment("config/lora_vae_ellipsis.yaml").adapt()'
```

The LoRA configuration has its regularizer enabled for use by the ablation. To train a single ordinary LoRA model, set `lora.regularizer` to `null`, and restore it before running the ablation. The source run directory is fixed, so retraining overwrites its checkpoints. `ellipse_dataset` is also accepted as a dataset alias.

To run the ellipse ablation after training the source model:

```bash
./.venv/bin/python scripts/run_ablation.py config/ablation_vae_ellipsis.yaml
```

The ablation uses the same grid as the lines study, except it includes 20 transformations and tests M = 5, 10, and 20. The four additional intensity transformations act on the ellipses' grayscale pixels. Results are saved in `ablations/vae_ellipsis_rotated_ellipsis_output_gram`. Choose a new output directory when rerunning with a different source checkpoint at the same path, so that existing models and metrics are not reused.
