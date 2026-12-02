# Upper-EMNIST clipped run: backward overflow at epoch 42

Investigation of the failure snapshot supplied on 2026-11-04. Production
training code and YAML files are unchanged by this investigation. The numerical
remedy below was tested offline on copies of the captured state.

Snapshot SHA-256:
`72df62e2518e5185fbe78297fcfbdb138717cb507222a83c05ae6c6841264d6a`.
This is a different snapshot from the November 3 forward-overflow investigation.
The detailed probe outputs are in
[the accompanying JSON](target_geometry_clipped_failure_analysis.json).

## Confirmed failure and clipping configuration

Run: `target_geometry_full_seed_42_eta_10_B_32_0662f90441`.
Full view, eta=10, geometry B=32, dual LR=0.01, model Adam LR=0.01, seed=42.
The snapshot explicitly contains `training.gradient_clipping.enabled: true`
and `max_norm: 100.0`. Thor used PyTorch 2.14.0+cu130 / CUDA 13.0.

The failure occurred during backward at epoch 42, batch 419, after 23,255
completed Adam updates. All saved parameters and optimizer tensors are finite.
The largest absolute first moment is 8.3242; the largest second moment is 3581;
`sqrt(sum(exp_avg_sq))` across all optimizer parameters is 64.3747. These
moments are consistent with the configured global gradient cap, unlike the
enormous moments in the previous unclipped failure. A snapshot does not itself
record every historical clipping invocation.

| Captured GPU quantity | Value |
| --- | ---: |
| Mean VAE/primal loss | 3.8517611e35 |
| Maximum posterior log-variance | 86.9486771 |
| Maximum posterior variance | 5.7720574e37, finite |
| Target distortion | 0.4167267 |
| Source-chart distortion | 0.3970797 |
| Real-input Gram energy | 338541.9375 |
| Nonfinite first-convolution LoRA A gradients | 6 / 72 |
| Nonfinite first-convolution LoRA B gradients | 4 / 256 |

The GPU ATen replay identifies the first nonfinite operation as
`aten.convolution_backward.default`, in the first encoder LoRA B convolution
(`adapters/lora.py`, `LoRAConv2d.adapter_forward`). Its inputs are finite,
including an incoming activation gradient as large as 8.86997e37. The weight
gradient is a reduction over batch and spatial positions. Four resulting weight
gradient entries are infinite, although its input gradients remain finite.
The subsequent backward through LoRA A also produces infinite parameter gradients.

The trainer's order is backward -> gradient finiteness guard -> clipping ->
Adam -> dual update. The guard correctly stopped this batch before clipping,
Adam or dual ascent. Moving clipping ahead of the guard cannot recover already
infinite gradients. The FP64 norm calculation in the clipping helper protects
the norm calculation only; it does not change convolution-backward arithmetic.

## The KL term independently reproduces the overflow

The Gaussian KL contains `exp(log_variance)`, and its log-variance derivative
is proportional to the same exponential. It can therefore have finite forward
values but derivatives which overflow after multiplication and accumulation
through the encoder. Geometry's input energy is nonzero and its distortions
are finite. No division by a zero Gram denominator is implicated.

On the saved weights and training images, an isolated **KL-only** backward
reproduces nonfinite gradients in the same two parameter tensors in CPU FP32.
No sampled reconstruction or geometry loss is needed for this reproduction.
CPU FP64 gives finite KL gradients with:

- Maximum absolute LoRA A gradient: **3.85160e38**.
- Maximum absolute LoRA B gradient: **4.71017e38**.
- Global gradient norm: **2.08695e39**.

Those individual maxima exceed the largest finite FP32 value, approximately
**3.40282e38**. The mathematical raw gradient cannot be stored in FP32, even
though the intended clipped gradient, of norm 100, can be stored easily.

CPU log-variance is about 86.96775 versus the captured GPU value 86.94868;
CPU and CUDA arithmetic are not bitwise identical. The CPU reproduction has
7 nonfinite A entries and 5 B entries, rather than the GPU's 6 and 4. The
captured GPU trace establishes the actual failing operation; the independent
CPU probes establish the KL-only mechanism, not an exact CUDA replay.

## Why a clipped optimizer still reached this state

The last Adam update can be approximately reversed from its saved first and
second moments. FP32 rounding prevents exact recovery of the previous weights.
On the **same failing images**, CPU FP64 evaluation gives:

| State | Maximum posterior log-variance |
| --- | ---: |
| Approximately before the last completed Adam update | 0.25325 |
| Captured state, after that update | 86.96775 |

The same comparison on the geometry images is 0.23475 -> 81.64573. The largest
reconstructed coordinate change in that last update is approximately 0.03067.
This supports a sudden last-update overshoot, affecting both image banks.
A cap on the gradient entering Adam does **not** directly cap Adam's adaptive
parameter step or the resulting change in network outputs. The snapshot does
not contain the preceding raw gradients, so their separate KL/reconstruction/
geometry contributions cannot be recovered exactly.

The events are consistent with a sudden event: the failing model's completed
epoch-41 train/validation losses are 153.2985/153.4503, with mean train KL 28.6580.
The other pulled clipped full-view run survived a finite KL spike of about
1.17e25 at epoch 82 and logged through epoch 153; target-only survived a spike
of about 6.64e15 at epoch 56 and logged through epoch 149. The clipped ordinary
LoRA baseline reached epoch 160 with finite logged values. These records do
not establish completion of the interrupted regularized runs.

## Tested numerical remedy, preserving the current clipped update

Backpropagate a uniformly downscaled **complete primal loss**, then combine
unscaling and global clipping in one operation. Do not first reconstruct the
unrepresentable raw gradient in FP32.

For the current clipping rule, write `g = grad(L)`, cap `C = 100`, existing
clipping epsilon `epsilon = 1e-6`, and a positive numerical scale `s`. Backward
computes `u = grad(s*L) = s*g`. The desired result is exactly:

```
h = g * min(1, C / (norm(g) + epsilon))
  = u * min(1/s, C / (norm(u) + s*epsilon))
```

Calculate the norm and multiplier in FP64, on the GPU when training on CUDA.
This preserves the complete gradient direction, original cap, optimizer LR,
eta, calibration, loss definition and dual update in exact arithmetic. As
with other numerical representation changes, floating-point results need not
be bitwise identical. A production retry must use the same images, geometry
batch and VAE noise, with no optimizer/dual/sampler advance on the failed attempt.

An offline full-primal probe, with fixed CPU FP32 Gaussian noise promoted to
the probe dtype (**not the original CUDA draw**), obtained:

| Computation on captured state | Backward | Next same-batch VAE loss after one clipped Adam step |
| --- | --- | ---: |
| Ordinary FP32 | Nonfinite A and B gradients | No update |
| FP64 reference, cap 100 | Finite | 149.8118783 |
| FP32 backward scaled by 2^-16, combined unscale/clip, cap 100 | Finite | 149.8118744 |

The scaled FP32 clipped gradient differs from the FP64 reference by **1.7891e-7
relative L2 error**, with cosine similarity 0.9999999999999871. Both optimizer
states remain finite; both next same-batch log-variance maxima are about 0.39046.
The largest parameter difference after the step is 7.22e-7. Separate identity
checks pass for zero, sub-cap and super-FP32-range gradient vectors.

This is a demonstrated remedy for **this finite-forward backward-overflow
case**, not a guarantee that an entire LR=0.01 trajectory remains well behaved.
It cannot by itself repair a future forward exponential overflow. No production
retry/scaling behavior or training configuration has been changed here.

References: [PyTorch norm clipping](https://docs.pytorch.org/docs/2.14/generated/torch.nn.utils.clip_grad_norm_.html),
[PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html).
