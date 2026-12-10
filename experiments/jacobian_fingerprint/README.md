# How well does the anchor Jacobian predict the fingerprint?

**Decision. Use existing checkpoints.** The derivative and the finite response can both be measured at exactly the same weights. On the rotated-MNIST study, the Jacobian captures some of the output direction at $s=0.10$, but already makes substantial magnitude and direction errors. At $s=0.75$, its RMS prediction error exceeds the RMS output change for all three model types. Larger strengths can improve target quality even when they give a worse local approximation.

## Results

Each entry gives the **relative RMS response error**, pooled over 96 held-out MNIST test images, all 20 transformation families and all output pixels. Zero is exact. A value of one is the error of predicting no output change for every transformation. Ranges are the minimum and maximum across adaptation seeds 42, 17 and 73. The source checkpoint is shared, so its small range reflects seed-specific calibration only.

| Checkpoint | $s=0.01$ control | $s=0.10$ | $s=0.75$ | Pooled cosine at 0.10 → 0.75 |
|---|---:|---:|---:|---:|
| Pretrained VAE | 0.321–0.322 | 0.654–0.657 | 1.773–1.778 | 0.83 → 0.27 |
| Ordinary LoRA | 0.329–0.411 | 0.996–1.118 | 2.681–3.069 | 0.73–0.75 → 0.26–0.29 |
| Fingerprint LoRA | 0.384–0.413 | 1.042–1.266 | 2.881–2.950 | 0.67–0.74 → 0.23–0.24 |

For the seed-42 fingerprint model, increasing the strength raised the relative error by **1.61** (paired 95% image-bootstrap interval **1.49 to 1.75**). The increase was positive for every model and calibration seed. Family matters. On this checkpoint, contrast gave errors of 0.23 and 0.62 at the two requested strengths. Rotation gave 1.17 and 3.16, and isotropic scaling gave 2.39 and 5.44. An aggregate result does not apply equally to every probe.

![Relative RMS error by transformation on the seed-42 fingerprint checkpoint](results/family_errors.png)

**The distinction survives the Gram calculation.** On the seed-42 fingerprint model, the relative Frobenius error of the Jacobian-predicted raw Gram matrix was **4.63** at 0.10 and **14.36** at 0.75. Replacing both pretrained and adapted responses by their linear predictions also changed the held-out scalar penalty at 0.75 from **0.0102** to **13.97** (before multiplication by the training weight). This compares the same model pair, anchors, endpoints and normalization. These values estimate the regularizer on held-out images.

**Check on the quality premise.** In the [archived trace-normalized sweep](../../ablations/vae_mnist_rotated_mnist_output_gram/results/metrics.csv), the matched seed-42 runs with 20 families and weight $10^5$ have target FID **25.05 → 20.84** and target reconstruction MSE **0.007780 → 0.007433** when training strength rises from 0.10 to 0.75 (run IDs d895c65e51 and 493edb65e2). This verifies the trend for that comparison. The checkpoint diagnostic below uses the selected **raw-Gram** fingerprint models trained at 0.75, plus ordinary LoRA and the pretrained VAE. Probe strength varies within each model. This design has no causal estimate of how changing the training objective affects quality.

## What the comparison measures

Let $F(x)$ be the deterministic reconstruction, i.e. decode the posterior mean and apply the output sigmoid. For family $j$, use the **actual** input chord $\delta=T_{j,s}(x)-x$ and the family's achieved RMS displacement $\rho_j$ on the training anchors. Compare

$$
r=\frac{F(T_{j,s}(x))-F(x)}{\rho_j},\qquad
\ell=\frac{J_F(x)\,\delta}{\rho_j}.
$$

The training code's `model_response` returns the numerator. Its Gram calculation supplies the two RMS factors for the corresponding pair of families. For differentiable $F$, Taylor expansion gives $r-\ell=o(\|\delta\|)/\rho_j$. On a differentiable transformation path starting at the identity, with nonzero first-order family RMS, the normalized chord tends to the normalized path tangent. The response then tends to the corresponding directional derivative. At a finite strength the chord can point away from the initial transformation tangent. Evaluating the anchor Jacobian on the **same chord** isolates the model's linearization error from curvature of the transformation itself. The exact finite change integrates the model derivative along that chord where the map is differentiable. It can differ greatly from the derivative at its starting point.

* **Paired design.** Each seed uses its selected fingerprint checkpoint's original 300 source training anchors, bank order, configuration and saved calibration maxima. The saved 0.75 intensities are checked by remeasuring their training-anchor RMS. Other strengths use the production calibration search on those anchors. All three models within a seed receive identical endpoints and RMS denominators. All seeds use the same 96 randomly sampled MNIST official test images, disjoint from the training anchors. Calibration endpoints are constructed in training precision.
* **Evaluation.** Freeze all weights, enable the saved adapters, use evaluation mode and deterministic reconstructions. [PyTorch forward-mode autodiff](https://docs.pytorch.org/docs/2.12/generated/torch.func.jvp.html) computes each Jacobian–vector product directly. No encoder sampling, finite-difference derivative estimate, optimizer step or full Jacobian is needed.
* **Metrics.** Relative error is $\sqrt{\sum\|r-\ell\|^2 / \sum\|r\|^2}$. The pooled cosine is the dot product of all stacked response coordinates divided by their two norms. Larger responses contribute more to both scores. The family CSV also reports absolute RMS error and signal RMS. Raw Gram matrices $RR^\top/q$ use one row per family and $q$ output coordinates, per image. Gram error is the Frobenius norm of the stacked residual divided by the norm of the stacked finite Grams. The penalty averages squared adapted-minus-source Gram entries over images and family pairs.
* **Uncertainty.** Percentile intervals use 2,000 image bootstrap draws per checkpoint. A draw keeps all families and reuses the same images across strengths. These intervals describe sampling of test images conditional on the saved models and calibrations. The three adaptation seeds are displayed separately in the CSVs.
* **Numerical control.** On the pretrained VAE and the first eight test images, shrink the same 20 chords from the 0.75 bank and evaluate in float64. At fractions 1, 0.1, 0.01, 0.001 and 0.0001 of the original chord, relative error falls from **1.698 → 1.193 → 0.593 → 0.123 → 0.026**. These fractions interpolate fixed endpoints in pixel space. They are separate from the calibrated transformation strengths in the main table. Dataset-free tests check exact agreement for an affine map, the analytic quadratic remainder and parity with the production finite response and Gram calculation.

## Run

From the repository root, with the repository's Python environment, MNIST data and saved checkpoints available, run

```sh
# Quick default, one seed with the two requested strengths and the 0.01 control
.venv/bin/python experiments/jacobian_fingerprint/run.py

# Reproduce the full table and the float64 control
.venv/bin/python experiments/jacobian_fingerprint/run.py --seeds 42 17 73 --out experiments/jacobian_fingerprint/results
.venv/bin/python experiments/jacobian_fingerprint/check_local_limit.py
.venv/bin/python experiments/jacobian_fingerprint/plot.py

# Verify the diagnostic independently of the checkpoints
.venv/bin/python -m pytest -q experiments/jacobian_fingerprint/test_diagnostic.py
```

The full three-seed diagnostic took **70 seconds** on the local CPU with four threads. The default writes to a separate `output` folder beside the script. Use `--strengths 0.1 0.75` to omit the smaller control, `--images` to change sample size or `--out` to choose a fresh output directory. No training or ablation module imports this experiment.

[Per-model results and intervals](results/summary.csv) · [Paired strength differences](results/paired.csv) · [Family errors](results/families.csv) · [Calibration and achieved test RMS](results/calibration.csv) · [Scalar penalties](results/penalties.csv) · [Local-limit control](results/local_limit.csv) · [Checkpoint hashes and test indices](results/manifest.json)

## When training would add evidence

This experiment answers a question about the saved functions. It does not establish the errors seen at earlier optimization steps or show that nonlinearity caused the FID improvement. To study the trajectory, apply the same diagnostic to saved intermediate checkpoints at matched epochs. To test the quality mechanism, train a matched variant that replaces both finite Grams with JVP Grams, holding data, endpoints, seeds and update budget fixed and giving each objective the same validation budget for its weight. Compare target quality at comparable source retention. Neither follow-up is needed to establish the finite-strength approximation error reported here.
