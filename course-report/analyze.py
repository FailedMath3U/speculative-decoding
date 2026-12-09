"""Build the report's plots and controlled analyses from the full CPU run."""

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))

from speculative.policies import LengthNetwork, best_length
from speculative.traces import replay

RUN = PROJECT / "results" / "pythia"
BLUE, ORANGE, GRAY, GRID = "#285787", "#b84c24", "#566170", "#d9dee5"


def load_trace(split):
    return torch.load(RUN / "traces" / f"{split}.pt", weights_only=True)["trace"]


def throughput(trace, costs, choose):
    return replay(trace, costs, choose)["estimated_tokens_per_second"]


@torch.no_grad()
def shuffled_replay(metrics):
    torch.set_num_threads(1)
    train, test = load_trace("train"), load_trace("test")
    checkpoint = torch.load(RUN / "controllers.pt", weights_only=True)
    max_draft = checkpoint["max_draft"]
    budget = test["budget"]
    complete = [len(tokens) == budget for tokens in test["completions"]]
    count = sum(complete)
    if count < 2:
        raise ValueError("The prompt shuffle needs at least two full-length test continuations")
    # Unequal trajectories cannot be swapped at every offset. Keep the full
    # benchmark for the timing summary and use complete cases for this shuffle.
    rows = torch.tensor(complete).repeat_interleave(torch.tensor(list(map(len, test["completions"]))))
    test = {name: test[name][rows] for name in ("accepted", "hidden", "confidence")} | {
        "budget": budget, "completions": [tokens for tokens, keep in zip(test["completions"], complete) if keep]
    }
    survival = {}
    for name, state in checkpoint["networks"].items():
        network = LengthNetwork(checkpoint["features"][name], checkpoint["width"], max_draft)
        network.to(dtype=state["layers.0.weight"].dtype).load_state_dict(state)
        network.eval()
        survival[name] = network.survival(test[name])

    rng = np.random.default_rng(2026)
    permutations = [rng.permutation(count) for _ in range(1000)]
    base_costs = np.array([entry["median_seconds"] for entry in metrics["calibration"]])
    settings = []
    for factor in (0.5, 1.0, 2.0):
        costs = base_costs.copy()
        costs[1:] = base_costs[1] + factor * (base_costs[1:] - base_costs[1])
        cost_tensor = torch.tensor(costs, dtype=torch.float32)
        train_scores = {
            k: throughput(train, costs, lambda _row, cap, _state: min(k, cap))
            for k in range(1, max_draft + 1)
        }
        fixed = max(train_scores, key=train_scores.get)
        fixed_tps = throughput(test, costs, lambda _row, cap, _state: min(fixed, cap))
        setting = {"extra_cost_factor": factor, "fixed_length": fixed, "fixed_tps": fixed_tps,
                   "full_length_prompts": count, "models": {}}

        for name, predicted_survival in survival.items():
            # A permutation swaps complete sequences of controller outputs,
            # keeping the candidate cap and within-prompt offset unchanged.
            length_at_cap = torch.stack(
                [torch.zeros(len(predicted_survival), dtype=torch.long)]
                + [best_length(predicted_survival, cost_tensor, cap) for cap in range(1, max_draft + 1)],
                dim=-1,
            ).numpy().reshape(count, budget, max_draft + 1)

            def evaluate(decisions):
                rows = decisions.reshape(-1, max_draft + 1)
                return throughput(test, costs, lambda row, cap, _state: int(rows[row, cap]))

            aligned = evaluate(length_at_cap)
            shuffled = np.array([evaluate(length_at_cap[permutation]) for permutation in permutations])
            gain = 100 * (aligned / fixed_tps - 1)
            shuffled_gains = 100 * (shuffled / fixed_tps - 1)
            setting["models"][name] = {
                "aligned_tps": aligned,
                "aligned_gain_percent": gain,
                "shuffled_tps_median": float(np.median(shuffled)),
                "shuffled_gain_q025_q500_q975": np.percentile(shuffled_gains, [2.5, 50, 97.5]).tolist(),
                "gain_over_shuffled_median_percent": float(100 * (aligned / np.median(shuffled) - 1)),
            }
        settings.append(setting)
    return settings


def bootstrap_timing(metrics, run_dir=RUN):
    with (run_dir / "timings.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    count = metrics["settings"]["test_prompts"]
    repeats = metrics["settings"]["repeats"]
    methods = metrics["benchmark"]
    times = {name: np.full((repeats, count), np.nan) for name in methods}
    tokens = {name: np.zeros((repeats, count), dtype=int) for name in methods}
    for row in rows:
        name = row["method"]
        i, j = int(row["repeat"]) - 1, int(row["prompt_id"])
        assert np.isnan(times[name][i, j])
        times[name][i, j] = float(row["seconds"])
        tokens[name][i, j] = int(row["generated_tokens"])
    assert all(np.isfinite(values).all() for values in times.values())

    rng = np.random.default_rng(2026)
    indices = rng.integers(0, count, size=(10000, count))
    medians = {
        name: np.median(tokens[name][:, indices].sum(axis=-1) / times[name][:, indices].sum(axis=-1), axis=0)
        for name in methods
    }
    pairs = [("hidden", "fixed"), ("confidence", "fixed"), ("hidden", "confidence"), ("hidden", "matched_random")]
    if "online_threshold" in methods:
        pairs += [("online_threshold", "first_token_threshold"), ("online_threshold", "fixed")]
    if "first_confidence_length" in methods:
        pairs += [("online_threshold", "first_confidence_length")]
    return {
        f"{name}_vs_{reference}": {
            "bootstrap_gain_q025_q500_q975": np.percentile(100 * (medians[name] / medians[reference] - 1), [2.5, 50, 97.5]).tolist(),
            "paired_repeat_gains": [
                100 * (a / b - 1)
                for a, b in zip(methods[name]["tokens_per_second_by_repeat"], methods[reference]["tokens_per_second_by_repeat"])
            ],
        }
        for name, reference in pairs
    }


def plot_training(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.65), layout="constrained")
    panels = (
        ("hidden", "A   Hidden-state network", (0, 1.48), "upper left"),
        ("confidence", "B   Confidence-only network", (0.55, 0.62), "upper right"),
    )
    for ax, (name, title, limits, legend_position) in zip(axes, panels):
        history = metrics["training"][name]
        epochs = [row["epoch"] for row in history]
        best = min(history, key=lambda row: row["validation_nll"])
        ax.plot(epochs, [row["train_nll"] for row in history], color=BLUE, label="Training")
        ax.plot(epochs, [row["validation_nll"] for row in history], color=ORANGE,
                linestyle="--", label="Validation")
        ax.axvline(best["epoch"], color=GRAY, linewidth=1, linestyle=":", zorder=1)
        ax.scatter(best["epoch"], best["validation_nll"], color=ORANGE, edgecolor="white",
                   linewidth=0.7, zorder=4, label=f"Kept epoch {best['epoch']}")
        ax.set(title=title, xlabel="Epoch", ylabel="Masked binary cross-entropy",
               xticks=[1, 5, 10, 15, 20], xlim=(0.4, 20.6), ylim=limits)
        ax.legend(loc=legend_position)
    fig.savefig(HERE / "figures" / "training.svg")
    plt.close(fig)


def plot_acceptance(metrics):
    data = metrics["iid"]["test"]
    k = np.arange(1, 9)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.5, 2.65), layout="constrained")
    left.plot(k, data["empirical_survival"], marker="o", color=BLUE, label="Observed on test")
    left.plot(k, data["iid_survival"], marker="s", color=GRAY, linestyle="--", label="IID, fit on test")
    left.set(title="A   Probability all draft tokens match", xlabel="Draft length", ylabel="Probability", xticks=k, ylim=(0, 0.76))
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.legend(loc="upper right")

    for name, label, color, marker in (
        ("hidden", "Hidden state", BLUE, "o"), ("confidence", "Confidence only", ORANGE, "s"),
    ):
        bins = metrics["predictions"]["test"][name]["by_predicted_length_quartile"]
        right.plot(np.arange(1, 5), [entry["mean_observed"] for entry in bins], color=color, marker=marker, label=label)
    right.set(title="B   Realized length by prediction quartile", xlabel="Predicted agreement (low to high)", ylabel="Mean accepted tokens",
              xticks=[1, 2, 3, 4], ylim=(0, 4.1))
    right.legend(loc="upper left")
    fig.savefig(HERE / "figures" / "acceptance.svg")
    plt.close(fig)


def plot_replay(settings):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6), sharey=True, layout="constrained")
    for ax, name, title, color in zip(axes, ("hidden", "confidence"), ("A   Hidden-state network", "B   Confidence-only network"), (BLUE, ORANGE)):
        x = np.arange(3)
        values = [setting["models"][name] for setting in settings]
        low, middle, high = np.array([row["shuffled_gain_q025_q500_q975"] for row in values]).T
        ax.axhline(0, color=GRAY, linewidth=1, linestyle=":")
        ax.plot(x - .10, [row["aligned_gain_percent"] for row in values], marker="D", color=color, linewidth=1.7, label="Correct prompt")
        ax.errorbar(x + .10, middle, yerr=[middle-low, high-middle], fmt="o", color=GRAY, capsize=3, label="Shuffled prompts")
        ax.set(title=title, xticks=x, xticklabels=["Half", "Measured", "Double"], xlabel="Extra cost per longer proposal")
        ax.legend(loc="lower left")
    axes[0].set_ylabel("Replay gain vs. fixed")
    axes[0].yaxis.set_major_formatter(PercentFormatter(100))
    fig.savefig(HERE / "figures" / "replay.svg")
    plt.close(fig)


def main():
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.0, "axes.titlesize": 9.5,
        "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.grid.axis": "y", "axes.axisbelow": True, "grid.color": GRID,
        "grid.linewidth": .65, "legend.frameon": False, "legend.fontsize": 8.2,
        "svg.fonttype": "path",
    })
    (HERE / "figures").mkdir(exist_ok=True)
    metrics = json.loads((RUN / "metrics.json").read_text())
    replay_results = shuffled_replay(metrics)
    analysis = {"prompt_bootstrap": bootstrap_timing(metrics), "replay": replay_results}
    (HERE / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    plot_training(metrics)
    plot_acceptance(metrics)
    plot_replay(replay_results)


if __name__ == "__main__":
    main()
