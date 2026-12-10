"""Plot family-level errors for the selected seed-42 fingerprint checkpoint."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    with (RESULTS / "families.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == "fingerprint" and r["seed"] == "42"]
    errors = {(r["family"], float(r["strength"])): float(r["relative_error"]) for r in rows}
    names = sorted({name for name, _ in errors}, key=lambda n: errors[n, .75])
    fig, ax = plt.subplots(figsize=(7.4, 6.5), layout="constrained")
    a, b = ([errors[n, s] for n in names] for s in (.1, .75))
    y = range(len(names))
    ax.hlines(y, a, b, color="#bac7ce", linewidth=1.5)
    ax.axvline(1., ls="--", color="#687779", lw=.9)
    for s, x, c, marker in [(.1, a, "#185e80", "o"), (.75, b, "#b7431b", "D")]:
        ax.scatter(x, y, color=c, marker=marker, s=29, label=f"s = {s:.2f}", zorder=3)
    ax.set_yticks(y, [n.replace("_", " ").capitalize() for n in names], fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(left=0)
    ax.set_xlabel("RMS prediction error / RMS finite response")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("How well does the anchor Jacobian predict each transformation?\n"
                 "Fingerprint LoRA  ·  seed 42  ·  96 held-out MNIST images", loc="left", fontsize=12, pad=12)
    fig.savefig(RESULTS / "family_errors.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
