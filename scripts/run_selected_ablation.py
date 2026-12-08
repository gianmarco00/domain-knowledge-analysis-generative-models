"""Run one YAML of selected adaptation configurations across tasks and seeds."""

import argparse
from pathlib import Path

from domain_knowledge_analysis.experiments.selected_ablation import SelectedAblation


def main():
    default = Path(__file__).resolve().parents[1] / "config" / "ablation_vae_mnist_selected_seeds.yaml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, default=default, help="Multi-task YAML file.")
    parser.add_argument("--plan", action="store_true", help="Validate and list the runs without training or scoring.")
    args = parser.parse_args()
    ablation = SelectedAblation(args.config)
    if args.plan:
        ablation.print_plan()
        return
    try:
        ablation.run()
    except KeyboardInterrupt:
        print("\nAblation stopped. Completed checkpoints and saved scores are available for the next run.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
