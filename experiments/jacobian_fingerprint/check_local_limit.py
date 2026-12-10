"""Shrink the chords from the saved s=0.75 bank as a float64 numerical control."""
import argparse
import csv
import json
from pathlib import Path

import torch
from domain_knowledge_analysis.utils.dataset_utils import create_dataset, create_dataset_transformation
from run import ROOT, HERE, compare, load_model, moments, score, write_csv


def main(results):
    manifest = json.loads((results / "manifest.json").read_text())
    seed = manifest["seeds"][0]
    model, cfg = load_model(ROOT / manifest["checkpoints"][str(seed)]["source"]["path"], torch.float64)
    dataset = create_dataset(cfg, "mnist", train=False)
    x = torch.stack([dataset[i][0] for i in manifest["mnist_test_indices"][:8]]).double()
    with (results / "calibration.csv").open() as f:
        bank = [r for r in csv.DictReader(f) if int(r["seed"]) == seed and float(r["strength"]) == .75]
    if not bank:
        raise ValueError("The control requires results at s=0.75.")
    # Reuse the float32 endpoint images, then do chord interpolation and all inference in float64.
    ends = torch.stack([create_dataset_transformation(r["family"], float(r["intensity"]))(x.float())
                        for r in bank], 1).double()
    d = ends-x[:, None]
    scales = x.new_tensor([float(r["rho"]) for r in bank]).view(1, -1, 1)
    rows = []
    for t in (1., .1, .01, .001, .0001):
        r, j = compare(model.deterministic_forward, x, x[:, None] + t*d, t*scales)
        rows.append(dict(chord_fraction=t, seed=seed, images=len(x), **score(moments(r, j).numpy())))
        print(f"chord fraction {t:g}: relative error {rows[-1]['relative_error']:.6f}")
    write_csv(results / "local_limit.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, nargs="?", default=HERE / "results")
    main(p.parse_args().results)
