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
# Fixed table position of each model type, identical for every task.
COLUMN_ORDER = {"source-vae": 1, "ordinary-lora": 2, "trans-fingerprint": 3, "target-geometry-full": 4,
                "target-geometry-target-only": 5}
# Any image this script writes (current or earlier naming); others in the folder are left alone.
IMAGE_NAME = re.compile(r"^[a-z_]+__seed-\d+__set-[a-z0-9-]+__sample-\d+__col-\d+-[a-z0-9-]+__run-[a-z0-9-_]+\.png$")


def relative(path):
    path = Path(path).resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.as_posix()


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


def sample_set_of(curated):
    return "all" if curated["number"] == "all" else f"run-{curated['number']}"


def matching_archive(curated):
    """The archive file of this curated file's task, set, seed and exact checkpoints, if any."""
    stem = f"{curated['task']}__set-{sample_set_of(curated)}__seed-{curated['seed']}"
    hashes = list(curated["checkpoints"].values())
    candidates = sorted(ARCHIVE_DIR.glob(f"{stem}.json")) + sorted(ARCHIVE_DIR.glob(f"{stem}__models-*.json"))
    for path in candidates:
        archive = json.loads(path.read_text())
        if [c["sha256"] for c in archive["models"]] == hashes:
            return path, archive
    return ARCHIVE_DIR / f"{stem}{'__models-' + sha256(''.join(hashes).encode()).hexdigest()[:8] if candidates else ''}.json", None


def unarchived(curated):
    _, archive = matching_archive(curated)
    known = {s["sample_id"] for s in archive["samples"]} if archive else set()
    return [s for s in curated["saved"] if s["id"] not in known]


def update_archive(sources=None):
    """Add saved curated samples to the archive. Never removes archived samples.

    Each archive file covers one task, sample set, seed and exact set of checkpoints; when the
    selected models change, the samples go to a new file and the old file keeps the old images.
    """
    rows = metric_rows()
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    for source in (sources or sorted(CURATED_DIR.glob("*.json"))):
        try:
            archive_file(source, rows)
        except Exception as error:
            if sources:  # an explicit request (e.g. from the notebook) must not fail silently
                raise
            print(f"Skipped {Path(source).name}: {error}")


def archive_file(source, rows):
    curated = json.loads(Path(source).read_text())
    added = unarchived(curated) if curated["saved"] else []
    if not added:
        return
    path, archive = matching_archive(curated)
    if archive is None:
        archive = {"format": FORMAT, "task": curated["task"], "task_label": TASK_LABELS[curated["task"]],
                   "sample_set": sample_set_of(curated), "seed": curated["seed"],
                   "source_file": relative(source), "salt": curated["salt"],
                   "latent_dim": len(curated["saved"][0]["latent"]),
                   "rendering": "image = Vae.generate_images(n, z) = sigmoid(decoder(z)), values in [0, 1], "
                                "LoRA adapters enabled; shown in grayscale with vmin=0, vmax=1",
                   "models": describe_columns(curated, rows), "samples": []}
    archive["samples"] = sorted(archive["samples"] + [{"sample_id": s["id"], "latent": s["latent"]} for s in added],
                                key=lambda s: s["sample_id"])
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


def model_tag(column):
    return column["model_id"] or "source"


def image_name(archive, sample, column):
    return (f"{archive['task']}__seed-{archive['seed']}__set-{archive['sample_set']}"
            f"__sample-{sample['sample_id']:03d}__col-{COLUMN_ORDER[column['slug']]}-{column['slug']}"
            f"__run-{column['run_number']}__model-{model_tag(column)}.png")


README = """# Rendered curated samples

Generated by `scripts/render_sample_archive.py` from `../sample_archive/`. Do not edit by hand;
rerunning the script rewrites this folder (same file names, no duplicates).

File name: `<task>__seed-<seed>__set-<set>__sample-<id>__col-<column>-<model>__run-<run>__model-<model id>.png`

- task: rotated_mnist (MNIST → rotated MNIST), upper_emnist (MNIST → upper EMNIST), emnist (MNIST → EMNIST)
- seed: training seed of the adapted models (42, 17 or 73)
- set: `all` = curated with every selected regularized run side by side; `run-N` = curated with run N only
- sample: latent-vector id within (task, set, seed). All columns with the same task, seed, set and
  sample come from the same latent vector, so they form one table row.
- column + model: fixed table position, the same for every task: 1 source-vae, 2 ordinary-lora,
  3 trans-fingerprint (transformation fingerprint), 4 target-geometry-full, 5 target-geometry-target-only.
  A task without one of these models simply has no image for that column.
- run: selected-seed run number (`none` for the source VAE, `vanilla` for ordinary LoRA)
- model id: the trained model (`model_id` in the selected-seed metrics.csv; `source` for the source VAE).
  If a run was later replaced by a different model, both versions exist and differ only in this tag.

`manifest.csv` lists every image with these fields plus the method configuration, model id and checkpoint.
Images are {size}×{size} grayscale (28×28 decoder output upscaled ×{scale}, nearest neighbour).
"""


@torch.inference_mode()
def render(scale=8, archive_dir=None, image_dir=None):
    archive_dir, image_dir = Path(archive_dir or ARCHIVE_DIR), Path(image_dir or IMAGE_DIR)
    image_dir.mkdir(parents=True, exist_ok=True)
    cache, manifest, written = {}, [], {}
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
                if name in written:  # same sample and model in another archive file (models added later)
                    if written[name] != pixels.tobytes():
                        raise ValueError(f"Two archive files give different images for {name}.")
                    continue
                written[name] = pixels.tobytes()
                Image.fromarray(pixels).save(image_dir / name)
                manifest.append({"file": name, "task": archive["task"], "task_label": archive["task_label"],
                                 "seed": archive["seed"], "sample_set": archive["sample_set"],
                                 "sample_id": sample["sample_id"], "column": COLUMN_ORDER[column["slug"]],
                                 "model": column["slug"], "model_label": column["label"],
                                 "role": column["role"], "run_number": column["run_number"],
                                 "method": column["method"], "configuration": column["configuration"] or "",
                                 "model_id": model_tag(column), "checkpoint": column["checkpoint"],
                                 "archive": relative(path)})
    keep = {row["file"] for row in manifest}
    stale = [p for p in image_dir.glob("*.png") if IMAGE_NAME.match(p.name) and p.name not in keep]
    for p in stale:  # images of samples no longer in the archive
        p.unlink()
    manifest.sort(key=lambda r: (r["task"], r["seed"], r["sample_set"], r["sample_id"], r["column"], r["model_id"]))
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
