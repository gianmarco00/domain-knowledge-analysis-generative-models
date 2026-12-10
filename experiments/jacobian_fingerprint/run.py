"""Read-only checkpoint diagnostic for the rotated-MNIST reconstruction fingerprint."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from domain_knowledge_analysis.adapters.manager import LoRAManager
from domain_knowledge_analysis.utils.dataset_utils import (
    TRANSFORMATION_IMPLEMENTATION_VERSION, create_dataset, create_dataset_transformation,
)
from domain_knowledge_analysis.utils.utils import (
    calibrate_transformation, create_model, get_repo_root, measure_input_rms, select_anchor_points,
)

ROOT = get_repo_root()
HERE = Path(__file__).resolve().parent


def checkpoint_paths(seed):
    base = ROOT / "ablations"
    if seed == 42:
        fp = base / "vae_mnist_rotated_mnist_output_gram_unnormalized/models/output_gram_seed_42_eta_100_M_20_s_0.75_7798151e4d"
        lora = base / "vae_mnist_target_geometry/models/target_geometry_ordinary_lora_seed_42_eta_0_B_0_08409eae5f"
    else:
        models = base / "vae_mnist_selected_seeds/models/rotated_mnist"
        fp, = models.glob(f"3_seed_{seed}_*")
        lora, = models.glob(f"vanilla_seed_{seed}_*")
    return {k: p / "checkpoints/best.pt" for k, p in [("fingerprint", fp), ("ordinary", lora)]}


def load_model(path, dtype):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    model = create_model(cfg)
    if "lora" in cfg:
        manager = LoRAManager(model, cfg)
        manager.inject_adapters()
        manager.enable_adapters()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.eval().requires_grad_(False).to(dtype), cfg


def build_bank(cfg, anchors, images, strength):
    reg = cfg["lora"]["regularizer"]
    calibration = reg["calibration"]
    if calibration["transformation_implementation_version"] != TRANSFORMATION_IMPLEMENTATION_VERSION:
        raise ValueError("The saved and installed transformation versions differ.")
    bank, info = [], []
    batch = reg["calibration_batch_size"]
    for spec, saved in zip(reg["transformations"], calibration["transformations"], strict=True):
        name = spec["name"]
        if name != saved["name"] or saved["configured_intensity"] != spec["intensity"]:
            raise ValueError("Calibration does not match the configured transformation bank.")
        if strength == calibration["transformation_strength"]:
            t = create_dataset_transformation(name, saved["resolved_intensity"])
            rho = measure_input_rms(t, anchors, batch)
            if not math.isclose(rho, saved["achieved_input_rms"], rel_tol=1e-4, abs_tol=1e-7):
                raise ValueError(f"The training-anchor calibration could not be reproduced for {name}.")
        else:
            t, meta = calibrate_transformation(
                spec, anchors, strength * saved["maximum_input_rms"], batch, saved["maximum_strength"]
            )
            rho = meta["achieved_input_rms"]
        endpoint = t(images)
        bank.append(endpoint)
        info.append(dict(family=name, intensity=t.intensity, rho=rho, max_rho=saved["maximum_input_rms"],
                         test_input_rms=(endpoint - images).square().mean().sqrt().item()))
    return torch.stack(bank, dim=1), info


@torch.no_grad()
def compare(f, x, ends, scales):
    """All families of a minibatch. f operates independently on each image."""
    n, m = ends.shape[:2]
    base = x[:, None].expand_as(ends).reshape_as(ends.flatten(0, 1)).contiguous()
    y = ends.flatten(0, 1)
    fx, jdelta = torch.func.jvp(f, (base,), (y - base,))
    # Accumulate metrics in double precision, whether the model is float32 or float64.
    r = (f(y) - fx).reshape(n, m, -1).double() / scales
    local = jdelta.reshape_as(r).double() / scales
    return r, local


def gram(rows, trace=False):
    g = (rows @ rows.transpose(1, 2)) / rows.shape[-1]
    if trace:
        g = g / g.diagonal(dim1=1, dim2=2).sum(1).clamp_min(1e-12)[:, None, None]
    return g


def moments(r, local):
    # Last dimension holds per-output-coordinate moments for each (image, family).
    return torch.stack((r.square().mean(-1), local.square().mean(-1),
                        (r - local).square().mean(-1), (r * local).mean(-1)), -1)


def score(values):
    signal, pred, err, cross = values.reshape(-1, 4).mean(axis=0)
    return dict(signal_rms=np.sqrt(signal), error_rms=np.sqrt(err),
                relative_error=np.sqrt(err / signal) if signal > 0 else None,
                cosine=cross / np.sqrt(signal * pred) if signal * pred > 0 else None)


def relative_norm(a, b):
    # Error in b as an approximation to a, one Frobenius norm across all anchors.
    return ((a-b).norm() / a.norm()).item() if a.norm() > 0 else None


def bootstrap_errors(values, draws):
    # Resample entire images, preserving dependence across families and strengths.
    v = values.mean(axis=1)[draws].mean(axis=1)
    return np.sqrt(v[:, 2] / v[:, 0])


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def run(args):
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    dtype = getattr(torch, args.dtype)
    summary, families, calibration, paired, penalties = [], [], [], [], []
    manifest = dict(torch_version=str(torch.__version__), dtype=args.dtype, threads=args.threads,
                    sample_seed=args.sample_seed, seeds=args.seeds, strengths=args.strengths,
                    images=args.images, anchor_batch=args.batch, checkpoints={})
    draws = np.random.default_rng(20261210).integers(args.images, size=(2000, args.images))
    for seed in args.seeds:
        paths = checkpoint_paths(seed)
        fp_model, cfg = load_model(paths["fingerprint"], dtype)
        paths["source"] = ROOT / cfg["pretrained_model"]
        models = {"source": load_model(paths["source"], dtype)[0],
                  "ordinary": load_model(paths["ordinary"], dtype)[0], "fingerprint": fp_model}
        assert cfg["seed"] == seed and cfg["lora"]["regularizer"]["trace_normalization"] is False
        manifest["checkpoints"][seed] = {
            k: {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for k, p in paths.items()
        }
        anchors = select_anchor_points(cfg, "mnist", device="cpu")
        dataset = create_dataset(cfg, "mnist", train=False)
        if args.images > len(dataset):
            raise ValueError("Sample exceeds the MNIST test set.")
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.sample_seed))[:args.images]
        images = torch.stack([dataset[i][0] for i in indices.tolist()])
        manifest["mnist_test_indices"] = indices.tolist()
        boot = {}
        for s in args.strengths:
            ends, info = build_bank(cfg, anchors, images, s)
            calibration.extend(dict(seed=seed, strength=s, **row) for row in info)
            scales = torch.tensor([v["rho"] for v in info], dtype=torch.float64).view(1, -1, 1)
            g_by_model = {}
            for label, model in models.items():
                stats, finite, linear = [], [], []
                for x, y in zip(images.split(args.batch), ends.split(args.batch)):
                    r, local = compare(model.deterministic_forward, x.to(dtype), y.to(dtype), scales)
                    stats.append(moments(r, local))
                    finite.append(gram(r))
                    linear.append(gram(local))
                vals = torch.cat(stats).numpy()
                g, jg = torch.cat(finite), torch.cat(linear)
                if not np.isfinite(vals).all() or not torch.isfinite(g).all() or not torch.isfinite(jg).all():
                    raise ValueError(f"Nonfinite response for {label}, seed {seed}, strength {s}")
                g_by_model[label] = g, jg
                key = dict(seed=seed, model=label, strength=s)
                ci = boot[label, s] = bootstrap_errors(vals, draws)
                summary.append(dict(**key, **score(vals), ci_low=np.quantile(ci, .025),
                                    ci_high=np.quantile(ci, .975), raw_gram_error=relative_norm(g, jg)))
                for j, cal in enumerate(info):
                    families.append(dict(**key, family=cal["family"], **score(vals[:, j])))
                print(f"{seed} {label:11} s={s:g} relative error {summary[-1]['relative_error']:.3f}", flush=True)
            gs, js = g_by_model["source"]
            for label in ("ordinary", "fingerprint"):
                g, jg = g_by_model[label]
                penalties.append(dict(seed=seed, model=label, strength=s,
                                      finite_penalty=(g-gs).square().mean().item(),
                                      local_penalty=(jg-js).square().mean().item()))
        if {.1, .75}.issubset(args.strengths):
            for label in models:
                diff = boot[label, .75] - boot[label, .1]
                scores = {r["strength"]: r["relative_error"] for r in summary
                          if r["seed"] == seed and r["model"] == label}
                paired.append(dict(seed=seed, model=label, error_increase=scores[.75]-scores[.1],
                                   ci_low=np.quantile(diff, .025), ci_high=np.quantile(diff, .975)))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("summary", summary), ("families", families), ("calibration", calibration),
                       ("paired", paired), ("penalties", penalties)]:
        if rows:
            write_csv(args.out / f"{name}.csv", rows)
    manifest["wall_seconds"] = round(time.perf_counter() - start, 2)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {args.out} in {manifest['wall_seconds']} seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, choices=(42, 17, 73), default=[42])
    p.add_argument("--strengths", nargs="+", type=float, default=[.01, .1, .75])
    p.add_argument("--images", type=int, default=96)
    p.add_argument("--batch", type=int, default=4, help="Images per minibatch, each with 20 endpoints")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--sample-seed", type=int, default=812)
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    p.add_argument("--out", type=Path, default=HERE / "output")
    args = p.parse_args()
    if min(args.batch, args.images, args.threads) < 1 or not all(0 < s <= 1 for s in args.strengths):
        p.error("Counts must be positive and strengths must be in (0, 1].")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.strengths)) != len(args.strengths):
        p.error("Seeds and strengths must be unique.")
    run(args)
