"""Repeat explicitly selected adaptation runs across seeds and report test metrics."""

import csv
import math
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from statistics import fmean, stdev
from tempfile import NamedTemporaryFile

from domain_knowledge_analysis import utils
from .ablation import Ablation
from .ablation_utils import save_rows, save_yaml, training_config_id


METRICS = ("test_target_fid", "test_adapted_target_mse", "test_adapted_source_mse")


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def metric_values(row):
    values = {metric: float(row[metric]) for metric in METRICS}
    if any(not math.isfinite(value) or value < 0 for value in values.values()):
        raise ValueError(f"Invalid test metrics for {row.get('model_id', 'model')}.")
    return values


def config_label(regularizer):
    if regularizer is None:
        return "Vanilla LoRA", "η=0"
    eta = regularizer["eta"]
    if regularizer["mode"] == "target_geometry":
        view = regularizer["view"].replace("_", " ")
        size = regularizer["geometry_batch_size"]
        rate = regularizer["dual_learning_rate"]
        return f"Target geometry, {view}", f"η={eta:g}, B={size}, dual LR={rate:g}"
    if regularizer["mode"] == "output_gram":
        count = len(regularizer["transformations"])
        strength = regularizer["transformation_strength"]
        trace = "on" if regularizer.get("trace_normalization", True) else "off"
        return "Transformation fingerprint", f"η={eta:g}, M={count}, s={strength:g}, trace {trace}"
    raise ValueError(f"Unsupported selected regularizer: {regularizer['mode']!r}.")


def write_csv(rows, path):
    """Keep the previous results readable if an incremental write is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        save_rows(rows, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def render_table(rows, seeds, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(15, 1.4 + 0.42 * len(rows)), facecolor="white")
    FigureCanvasAgg(figure)
    figure.text(0.03, 0.965, "Selected adaptation configurations", fontsize=19, weight="bold", va="top")
    figure.text(0.03, 0.89, f"Test metrics, mean ± sample SD across seeds {seeds}. Lower is better.",
                fontsize=11, color="#455468", va="top")
    axis = figure.add_axes((0.025, 0.035, 0.95, 0.79))
    axis.axis("off")
    cells = []
    for row in rows:
        metrics = []
        for metric, scale in zip(METRICS, (1, 1000, 1000)):
            mean, sd = row[metric + "_mean"] * scale, row[metric + "_std"] * scale
            metrics.append(f"{mean:.3f} ± {sd:.3f}")
        cells.append([row["task"], row["number"] or "—", row["method"], row["configuration"], *metrics])
    table = axis.table(cellText=cells, cellLoc="left", colLoc="left", bbox=(0, 0, 1, 1),
                       colLabels=["Adaptation task", "#", "Method", "Configuration", "FID",
                                  "Target MSE ×10⁻³", "Source MSE ×10⁻³"],
                       colWidths=[0.16, 0.04, 0.18, 0.23, 0.12, 0.135, 0.135])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (index, column), cell in table.get_celld().items():
        benchmark = index > 0 and rows[index - 1]["number"] == ""
        cell.set_edgecolor("white")
        cell.set_facecolor("#1a344c" if index == 0 else "#dcebf4" if benchmark else
                           "#f1f5f8" if index % 2 else "#fafbfc")
        cell.set_text_props(color="white" if index == 0 else "#182b3b",
                            weight="bold" if index == 0 or benchmark else "normal",
                            ha="right" if column >= 4 else "left")
        cell.PAD = 0.06
    figure.savefig(path, dpi=180)


class SelectedAblation(Ablation):
    """Use the ablation workers and scorers with an explicit multi-task run list."""

    def __init__(self, config_path):
        self.config = utils.load_config(config_path)
        self.repo_root = utils.get_repo_root()
        self.ablation_config = self.config["selected_ablation"]
        settings = self.ablation_config
        self.output_dir = self.repo_root / settings["output_dir"]
        self.reference_seed = settings["reference_seed"]
        self.seeds = settings["seeds"]
        if not isinstance(self.seeds, list) or not self.seeds:
            raise ValueError("Provide a reference seed and at least one new nonnegative integer seed.")
        all_seeds = [self.reference_seed, *self.seeds]
        if any(type(seed) is not int or seed < 0 for seed in all_seeds):
            raise ValueError("Seeds must be nonnegative integers.")
        if len(set(all_seeds)) != len(all_seeds):
            raise ValueError("Use distinct seeds, including the reference seed.")
        for key in ("parallel_models", "fid_batch_size", "fid_seed"):
            minimum = 0 if key == "fid_seed" else 1
            if type(settings[key]) is not int or settings[key] < minimum:
                raise ValueError(f"{key} must be an integer ≥ {minimum}.")
        self.fid = None
        self.fid_reference_key = None
        self.tasks = self.load_tasks(settings["tasks"])

    def load_tasks(self, tasks):
        if not tasks:
            raise ValueError("Provide at least one adaptation task.")
        historical = {}
        numbers = set()
        plans = {}
        for task_id, task in tasks.items():
            if not task_id or Path(task_id).name != task_id or task_id in {".", ".."}:
                raise ValueError(f"Task key must be a directory name: {task_id!r}.")
            if not task["candidates"]:
                raise ValueError(f"Provide at least one candidate for {task_id}.")
            choices = [("", task["benchmark"]), *task["candidates"].items()]
            plans[task_id] = []
            for number, choice in choices:
                if number != "" and (type(number) is not int or number < 1 or number in numbers):
                    raise ValueError(f"Candidate numbers must be unique positive integers: {number!r}.")
                numbers.add(number)
                study = Path(choice["study"])
                metrics_path = study / "results" / "metrics.csv"
                if study not in historical:
                    historical[study] = {row["model_id"]: row for row in read_rows(self.repo_root / metrics_path)}
                row = historical[study].get(str(choice["model_id"]))
                if row is None:
                    raise ValueError(f"Model {choice['model_id']} is absent from {metrics_path}.")
                config_path = study / "models" / Path(row["model_dir"]).name / "config.yaml"
                config = utils.load_config(self.repo_root / config_path)
                if int(row["seed"]) != self.reference_seed or config["seed"] != self.reference_seed:
                    raise ValueError(f"{config_path} does not use reference seed {self.reference_seed}.")
                if int(row["fid_seed"]) != self.ablation_config["fid_seed"]:
                    raise ValueError(f"{metrics_path} uses a different FID seed for {row['model_id']}.")
                regularizer = config["lora"]["regularizer"]
                if (number == "") != (regularizer is None):
                    raise ValueError(f"Expected only the benchmark to use vanilla LoRA: {config_path}.")
                if config["lora"]["transformed_dataset"]["name"] != task_id:
                    raise ValueError(f"{config_path} does not target {task_id}.")
                unregularized = {**config, "lora": {**config["lora"], "regularizer": None}}
                identity = (training_config_id(unregularized), config["paths"]["dataset_dir"], config["scoring"])
                if number == "":
                    benchmark_identity = identity
                elif identity != benchmark_identity:
                    raise ValueError(f"{config_path} does not share the benchmark training and scoring settings.")
                method, description = config_label(regularizer)
                metadata = {"task": task["label"], "task_id": task_id, "number": number,
                            "method": method, "configuration": description}
                reference = {**metadata, "seed": self.reference_seed, "model_id": row["model_id"],
                             "config_path": str(config_path), "metrics_origin": str(metrics_path),
                             "fid_seed": int(row["fid_seed"]),
                             **metric_values(row), "checkpoint_hash": row["checkpoint_hash"], "fid_key": row["fid_key"]}
                plans[task_id].append((metadata, config, reference))
        return plans

    def print_plan(self):
        count = sum(len(choices) for choices in self.tasks.values()) * len(self.seeds)
        print(f"{count} new runs on seeds {self.seeds}; reference seed {self.reference_seed}.")
        for choices in self.tasks.values():
            print(choices[0][0]["task"])
            for metadata, _, reference in choices:
                number = metadata["number"] or "benchmark"
                print(f"  {number}: {metadata['method']} ({metadata['configuration']}) [{reference['model_id']}]")

    def task_runs(self, task_id, choices):
        for metadata, original, _ in choices:
            for seed in self.seeds:
                config = deepcopy(original)
                config["seed"] = seed
                model_id = training_config_id(config)
                number = metadata["number"] or "vanilla"
                model_dir = self.output_dir / "models" / task_id / f"{number}_seed_{seed}_{model_id}"
                config_path = model_dir / "config.yaml"
                config["paths"]["run_dir"] = str(model_dir)
                if not config_path.exists() or utils.load_config(config_path) != config:
                    save_yaml(config, config_path)
                yield {**metadata, "model_id": model_id, "model_dir": model_dir,
                       "config_path": config_path, "seed": seed}

    @staticmethod
    def row_key(row):
        return row["task_id"], str(row["number"]), int(row["seed"]), row["model_id"]

    def score_task(self, saved, rows, metrics_path):
        loaders = {}
        for index, run in enumerate(self.runs, start=1):
            print(f"Scoring {index}/{len(self.runs)}: {run['model_dir'].name}")
            seed = run["seed"]
            if seed not in loaders:
                config = utils.load_config(run["config_path"])
                loader = utils.create_testing_dataloaders(config, config["lora"]["transformed_dataset"])
                loaders[seed] = (loader, *self.prepare_fid(loader))
            loader, reference_key, fid_key = loaders[seed]
            checkpoint = run["model_dir"] / "checkpoints" / "best.pt"
            checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
            key = self.row_key(run)
            cached = saved.get(key, {})
            if cached.get("checkpoint_hash") == checkpoint_hash and cached.get("fid_key") == fid_key:
                metrics = metric_values(cached)
            else:
                experiment = self.load_or_train(run)
                try:
                    metrics = metric_values(self.evaluate(experiment, loader, reference_key))
                finally:
                    experiment.logger.close()
            rows[key] = {**{k: str(v) if isinstance(v, Path) else v for k, v in run.items()},
                         "metrics_origin": "rerun", "fid_seed": self.ablation_config["fid_seed"], **metrics,
                         "checkpoint_hash": checkpoint_hash, "fid_key": fid_key}
            write_csv(list({**saved, **rows}.values()), metrics_path)

    def run(self):
        self.print_plan()
        results = self.output_dir / "results"
        metrics_path = results / "metrics.csv"
        saved = {self.row_key(row): row for row in read_rows(metrics_path)} if metrics_path.exists() else {}
        rows = {self.row_key(reference): reference for choices in self.tasks.values() for _, _, reference in choices}
        write_csv(list({**saved, **rows}.values()), metrics_path)
        seeds = [self.reference_seed, *self.seeds]
        summary = []
        for task_id, choices in self.tasks.items():
            print(f"\n{choices[0][0]['task']}")
            self.runs = list(self.task_runs(task_id, choices))
            for key in (self.row_key(run) for run in self.runs):
                if key in saved:
                    rows[key] = saved[key]
            self.train_models()
            self.score_task(saved, rows, metrics_path)
            self.fid = None
            self.fid_reference_key = None
            for metadata, _, reference in choices:
                matching = [rows[self.row_key(run)] for run in self.runs if run["number"] == metadata["number"]]
                aggregate = {**metadata, "n_seeds": len(seeds), "seeds": ", ".join(map(str, seeds))}
                for metric in METRICS:
                    values = [float(row[metric]) for row in [reference, *matching]]
                    aggregate[metric + "_mean"] = fmean(values)
                    aggregate[metric + "_std"] = stdev(values)
                summary.append(aggregate)
        write_csv(list(rows.values()), metrics_path)
        write_csv(summary, results / "summary.csv")
        render_table(summary, ", ".join(map(str, seeds)), results / "summary.png")
        print(f"Results saved in: {results}")
        return summary
