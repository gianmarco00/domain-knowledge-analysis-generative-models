"""Archive curated selected-seed samples and render them as tagged PNG files.

The archive (one JSON per task, sample set and seed) is self-contained: it stores
each sample's latent vector and, for every image column, the checkpoint path,
its SHA-256 and the run metadata. Rendering needs only this archive and the
checkpoints, not the curation notebook.

    python scripts/render_sample_archive.py              # render PNGs from the archive
    python scripts/render_sample_archive.py --update-archive  # first add new curated samples
"""

import argparse
import csv
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from domain_knowledge_analysis import utils
from domain_knowledge_analysis.adapters import LoRAManager


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "ablations" / "vae_mnist_selected_seeds" / "results"
CURATED_DIR = RESULTS / "curated_samples"
ARCHIVE_DIR = RESULTS / "sample_archive"
IMAGE_DIR = RESULTS / "sample_archive_images"
FORMAT = "selected-seed-sample-archive/1"
TASK_LABELS = {"rotated_mnist": "MNIST → rotated MNIST", "upper_emnist": "MNIST → upper EMNIST",
               "emnist": "MNIST → EMNIST"}
METHOD_SLUGS = {"Transformation fingerprint": "trans-fingerprint",
                "Target geometry, full": "target-geometry-full",
                "Target geometry, target only": "target-geometry-target-only"}
METHOD_LABELS = {"Transformation fingerprint": "Trans. fingerprint", "Target geometry, full": "Full",
                 "Target geometry, target only": "Target only"}
IMAGE_NAME = re.compile(r"^[a-z_]+__seed-\d+__set-[a-z0-9-]+__sample-\d+__col-\d+-[a-z0-9-]+__run-[a-z0-9]+\.png$")


def relative(path):
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- archiving

def metric_rows():
    with (RESULTS / "metrics.csv").open(newline="") as stream:
        return {(r["task_id"], r["number"], int(r["seed"])): r for r in csv.DictReader(stream)}


def checkpoint_of(row):
    """Same location rule as the curation notebook."""
    if row["metrics_origin"] == "rerun":
        name = f"{row['number'] or 'vanilla'}_seed_{row['seed']}_{row['model_id']}"
        return RESULTS.parent / "models" / row["task_id"] / name / "checkpoints" / "best.pt"
    return (REPO_ROOT / row["config_path"]).parent / "checkpoints" / "best.pt"


def describe_columns(curated, rows):
    task, seed, number = curated["task"], curated["seed"], curated["number"]
    columns = []
    for key, digest in curated["checkpoints"].items():  # stored in the notebook's column order
        if key == "source":
            ordinary = torch.load(checkpoint_of(rows[(task, "", seed)]), map_location="cpu", weights_only=False)
            path = REPO_ROOT / ordinary["config"]["pretrained_model"]
            entry = {"slug": "source-vae", "label": "Source VAE", "role": "source", "run_number": "none",
                     "method": "Source VAE (pretrained on MNIST, no adaptation)", "configuration": None,
                     "model_id": None, "lora": False}
        else:
            run = "" if key == "ordinary" else str(number) if key == "regularized" else key.removeprefix("run_")
            row = rows[(task, run, seed)]
            path = checkpoint_of(row)
            if key == "ordinary":
                entry = {"slug": "ordinary-lora", "label": "Ordinary LoRA", "role": "ordinary_lora",
                         "run_number": "vanilla"}
            else:
                entry = {"slug": METHOD_SLUGS[row["method"]], "label": METHOD_LABELS[row["method"]],
                         "role": "regularized", "run_number": run}
            entry.update({"method": row["method"], "configuration": row["configuration"],
                          "model_id": row["model_id"], "lora": True})
        if file_hash(path) != digest:
            raise ValueError(f"{relative(path)} differs from the checkpoint the samples were curated with.")
        columns.append({"column": len(columns) + 1, **entry, "checkpoint": relative(path), "sha256": digest})
    return columns


def update_archive():
    """Add saved curated samples to the archive. Never removes archived samples."""
    rows = metric_rows()
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for source in sorted(CURATED_DIR.glob("*.json")):
        curated = json.loads(source.read_text())
        if not curated["saved"]:
            continue
        sample_set = "all" if curated["number"] == "all" else f"run-{curated['number']}"
        path = ARCHIVE_DIR / f"{curated['task']}__set-{sample_set}__seed-{curated['seed']}.json"
        columns = describe_columns(curated, rows)
        archive = json.loads(path.read_text()) if path.exists() else None
        if archive and [c["sha256"] for c in archive["models"]] != [c["sha256"] for c in columns]:
            path = path.with_name(path.stem + f"__models-{sha256(json.dumps(columns).encode()).hexdigest()[:8]}.json")
            archive = json.loads(path.read_text()) if path.exists() else None
        if archive is None:
            archive = {"format": FORMAT, "task": curated["task"], "task_label": TASK_LABELS[curated["task"]],
                       "sample_set": sample_set, "seed": curated["seed"],
                       "source_file": relative(source), "salt": curated["salt"],
                       "latent_dim": len(curated["saved"][0]["latent"]),
                       "rendering": "image = Vae.generate_images(n, z) = sigmoid(decoder(z)), values in [0, 1], "
                                    "LoRA adapters enabled; shown in grayscale with vmin=0, vmax=1",
                       "models": columns, "samples": []}
        known = {s["sample_id"] for s in archive["samples"]}
        added = [{"sample_id": s["id"], "latent": s["latent"]} for s in curated["saved"] if s["id"] not in known]
        archive["samples"] = sorted(archive["samples"] + added, key=lambda s: s["sample_id"])
        path.write_text(json.dumps(archive, indent=1, ensure_ascii=False) + "\n")
        print(f"{relative(path)}: {len(archive['samples'])} sample(s), {len(added)} new")


# ---------------------------------------------------------------- rendering

def load_model(column, cache):
    path = REPO_ROOT / column["checkpoint"]
    if path not in cache:
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {column['checkpoint']}")
        if file_hash(path) != column["sha256"]:
            raise ValueError(f"{column['checkpoint']} is not the archived checkpoint (hash mismatch).")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = utils.create_model(checkpoint["config"])
        manager = None
        if column["lora"]:
            manager = LoRAManager(model, checkpoint["config"])
            manager.inject_adapters()
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if manager:
            manager.enable_adapters()
        cache[path] = model.eval()  # CPU keeps the output identical across machines
    return cache[path]


def image_name(archive, sample, column):
    return (f"{archive['task']}__seed-{archive['seed']}__set-{archive['sample_set']}"
            f"__sample-{sample['sample_id']:03d}__col-{column['column']}-{column['slug']}"
            f"__run-{column['run_number']}.png")


README = """# Rendered curated samples

Generated by `scripts/render_sample_archive.py` from `../sample_archive/`. Do not edit by hand;
rerunning the script rewrites this folder (same file names, no duplicates).

File name: `<task>__seed-<seed>__set-<set>__sample-<id>__col-<column>-<model>__run-<run>.png`

- task: rotated_mnist (MNIST → rotated MNIST), upper_emnist (MNIST → upper EMNIST), emnist (MNIST → EMNIST)
- seed: training seed of the adapted models (42, 17 or 73)
- set: `all` = curated with every selected regularized run side by side; `run-N` = curated with run N only
- sample: latent-vector id within (task, set, seed). All columns with the same task, seed, set and
  sample come from the same latent vector, so they form one table row.
- column: position in the row (1 = Source VAE, 2 = Ordinary LoRA, 3+ = regularized models)
- model: source-vae, ordinary-lora, trans-fingerprint, target-geometry-full, target-geometry-target-only
- run: selected-seed run number (`none` for the source VAE, `vanilla` for ordinary LoRA)

`manifest.csv` lists every image with these fields plus the method configuration, model id and checkpoint.
Images are {size}×{size} grayscale (28×28 decoder output upscaled ×{scale}, nearest neighbour).
"""


@torch.inference_mode()
def render(scale=8, archive_dir=ARCHIVE_DIR, image_dir=IMAGE_DIR):
    image_dir.mkdir(parents=True, exist_ok=True)
    cache, manifest = {}, []
    for path in sorted(Path(archive_dir).glob("*.json")):
        archive = json.loads(path.read_text())
        if archive.get("format") != FORMAT:
            raise ValueError(f"Unknown archive format in {path}")
        z = torch.tensor([s["latent"] for s in archive["samples"]], dtype=torch.float32)
        for column in archive["models"]:
            images = load_model(column, cache).generate_images(len(z), z).cpu().numpy()
            for sample, image in zip(archive["samples"], images):
                pixels = np.rint(np.clip(image[0], 0, 1) * 255).astype(np.uint8)
                pixels = pixels.repeat(scale, axis=0).repeat(scale, axis=1)
                name = image_name(archive, sample, column)
                Image.fromarray(pixels).save(image_dir / name)
                manifest.append({"file": name, "task": archive["task"], "task_label": archive["task_label"],
                                 "seed": archive["seed"], "sample_set": archive["sample_set"],
                                 "sample_id": sample["sample_id"], "column": column["column"],
                                 "model": column["slug"], "model_label": column["label"],
                                 "role": column["role"], "run_number": column["run_number"],
                                 "method": column["method"], "configuration": column["configuration"] or "",
                                 "model_id": column["model_id"] or "", "checkpoint": column["checkpoint"],
                                 "archive": relative(path)})
    keep = {row["file"] for row in manifest}
    stale = [p for p in image_dir.glob("*.png") if IMAGE_NAME.match(p.name) and p.name not in keep]
    for p in stale:  # images of samples no longer in the archive
        p.unlink()
    manifest.sort(key=lambda r: (r["task"], r["seed"], r["sample_set"], r["sample_id"], r["column"]))
    with (image_dir / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]) if manifest else ["file"])
        writer.writeheader()
        writer.writerows(manifest)
    (image_dir / "README.md").write_text(README.format(size=28 * scale, scale=scale))
    print(f"{len(manifest)} images from {len({r['archive'] for r in manifest})} archive file(s) "
          f"in {relative(image_dir)}; removed {len(stale)} stale image(s).")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--update-archive", action="store_true",
                        help="Add the samples currently saved by the curation notebook to the archive first.")
    parser.add_argument("--scale", type=int, default=8, help="Integer upscaling of the 28×28 images (default 8).")
    args = parser.parse_args()
    if args.update_archive:
        update_archive()
    render(scale=args.scale)


if __name__ == "__main__":
    main()
