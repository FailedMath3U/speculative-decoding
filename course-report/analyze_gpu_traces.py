"""Analyze saved FP16 Pythia traces without executing either language model."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from speculative.traces import fit_confidence_threshold, replay, replay_confidence_threshold


def load(split):
    path = ROOT / "kaggle_results/interactive-fp16/results/traces" / f"{split}.pt"
    return torch.load(path, weights_only=True, map_location="cpu")["trace"]


def prefix_indices(trace):
    lengths = [len(ids) for ids in trace["completions"]]
    owners = np.repeat(np.arange(len(lengths)), lengths)
    positions = np.concatenate([np.arange(length) for length in lengths])
    return owners, positions


def eligible(trace):
    owners, positions = prefix_indices(trace)
    # There must be room for four proposals and one target correction or bonus.
    keep = trace["budget"] - positions >= 5
    scores = trace["draft_confidence"].numpy()[keep]
    return owners[keep], scores[:, 0], scores[:, 2], trace["accepted"].numpy()[keep] >= 4


def stratified_agreement(validation, test, rng):
    _, first_val, third_val, _ = eligible(validation)
    owners, first, third, labels = eligible(test)
    cuts = np.quantile(first_val, [0.25, 0.5, 0.75])
    groups_val = np.searchsorted(cuts, first_val)
    groups = np.searchsorted(cuts, first)
    n_prompts = len(test["completions"])
    resamples = rng.integers(n_prompts, size=(10000, n_prompts))
    effects, resampled_effects = [], []
    rows = []
    for group in range(4):
        threshold = np.median(third_val[groups_val == group])
        row = {"validation_median": float(threshold)}
        rates, boot_rates = [], []
        for name, high in (("low", False), ("high", True)):
            mask = (groups == group) & ((third >= threshold) == high)
            counts = np.bincount(owners[mask], minlength=n_prompts)
            hits = np.bincount(owners[mask], weights=labels[mask], minlength=n_prompts)
            rate = float(hits.sum() / counts.sum())
            row[name] = {"prefixes": int(counts.sum()), "rate": rate}
            rates.append(rate)
            boot_rates.append(hits[resamples].sum(axis=1) / counts[resamples].sum(axis=1))
        effects.append(rates[1] - rates[0])
        resampled_effects.append(boot_rates[1] - boot_rates[0])
        rows.append(row)
    interval = np.quantile(np.mean(resampled_effects, axis=0), [0.025, 0.975])
    return {"first_confidence_cuts": cuts.tolist(), "groups": rows,
            "mean_difference": float(np.mean(effects)), "interval": interval.tolist()}


def work_by_excerpt(trace, costs, fixed=None, threshold=None, online=False):
    offset = 0
    work = []
    for completion in trace["completions"]:
        rows = slice(offset, offset + len(completion))
        sliced = {"budget": trace["budget"], "completions": [completion],
                  "accepted": trace["accepted"][rows]}
        if fixed is None:
            confidence = trace["draft_confidence"][rows]
            if not online:
                confidence = confidence[:, :1].expand_as(confidence)
            indices = torch.arange(1, confidence.shape[1] + 1)
            choices = torch.where(confidence < threshold, indices, confidence.shape[1]).amin(dim=1).tolist()
        else:
            choices = [fixed] * len(completion)
        result = replay(sliced, costs, lambda row, cap, state: min(choices[row], cap))
        guesses = sum(k * count for hist in result["length_counts_by_cap"].values() for k, count in hist.items())
        work.append((result["target_calls"], guesses))
        offset += len(completion)
    return np.array(work)


def policy_comparison(train, validation, test, rng):
    n = len(test["completions"])
    total = sum(map(len, test["completions"]))
    boot = rng.integers(n, size=(10000, n))
    rows = []
    for weight in (0.05, 0.20, 0.50):
        costs = [1 + weight * k for k in range(9)]
        fixed = max(range(1, 9), key=lambda k: replay(
            train, costs, lambda row, cap, state: min(k, cap))["estimated_tokens_per_second"])
        calls = {"fixed": work_by_excerpt(test, costs, fixed=fixed)}
        row = {"draft_cost": weight, "fixed_k": fixed}
        for name, online in (("first", False), ("online", True)):
            threshold, _ = fit_confidence_threshold(validation, costs, online=online)
            calls[name] = work_by_excerpt(test, costs, threshold=threshold, online=online)
            row[name + "_threshold"] = threshold
            # Use the live policy's replay routine as an independent consistency check.
            rate = replay_confidence_threshold(test, costs, threshold, online=online)
            assert np.isclose(total / rate, calls[name].sum(axis=0) @ [1, weight])
        work = {}
        for name, counts in calls.items():
            work[name] = counts @ [1, weight]
            row[name] = {"work_per_100": float(100 * work[name].sum() / total),
                         "target_calls_per_100": float(100 * counts[:, 0].sum() / total),
                         "draft_guesses_per_100": float(100 * counts[:, 1].sum() / total)}
        paired = 1 - work["online"][boot].sum(axis=1) / work["first"][boot].sum(axis=1)
        row["online_saving_vs_first"] = float(1 - work["online"].sum() / work["first"].sum())
        row["interval"] = np.quantile(paired, [0.025, 0.975]).tolist()
        rows.append(row)
    return rows


def plot_agreement(result):
    groups = result["groups"]
    positions = np.arange(1, 5)
    fig, ax = plt.subplots(figsize=(6.8, 2.1), layout="constrained")
    for name, color, label, dx in (("low", "#40628a", "Lower third-token confidence", -0.18),
                                    ("high", "#c6582e", "Higher third-token confidence", 0.18)):
        ax.bar(positions + dx, [row[name]["rate"] for row in groups], 0.34, color=color, label=label)
    ax.set_xticks(positions, ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    ax.set_xlabel("First-token confidence quartile")
    ax.set_ylabel("Four guesses match")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "figures/gpu-confidence.svg")
    plt.close(fig)


def cutoff_sweep(validation, test, costs):
    """Time the same stopping rule on saved traces over coarse and fine validation grids."""
    result = {}
    for name, cutoffs in (("per_token", [i / 20 for i in range(21)]),
                          ("per_token_fine", [i / 100 for i in range(24, 41)]),
                          ("product", [i / 100 for i in range(16, 30)])):
        rates = {"cutoffs": cutoffs}
        for split, trace in (("validation", validation), ("test", test)):
            if name != "product":
                rates[split] = [replay_confidence_threshold(trace, costs, tau, online=True)
                                for tau in cutoffs]
                continue
            survival_proxy = trace["draft_confidence"].cumprod(dim=1)
            positions = torch.arange(1, survival_proxy.shape[1] + 1)
            rates[split] = []
            for tau in cutoffs:
                lengths = torch.where(survival_proxy < tau, positions, survival_proxy.shape[1]).amin(dim=1).tolist()
                rates[split].append(replay(trace, costs, lambda row, cap, _: min(lengths[row], cap))[
                    "estimated_tokens_per_second"
                ])
        winner = max(range(len(cutoffs)), key=rates["validation"].__getitem__)
        rates["selected_on_validation"] = cutoffs[winner]
        result[name] = rates
    return result


def plot_cutoff_sweep(result):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 1.95), layout="constrained")
    for ax, (name, title) in zip(axes, (("per_token_fine", "Per-token confidence"),
                                       ("product", "Product of confidences"))):
        sweep = result[name]
        for split, label, color, marker in (("validation", "Validation", "#285787", "o"),
                                            ("test", "Test", "#bb5938", "s")):
            ax.plot(sweep["cutoffs"], sweep[split], color=color, marker=marker,
                    linewidth=1.15, markersize=2.45, label=label)
        chosen = sweep["selected_on_validation"]
        ax.axvline(chosen, color="#4b5968", linestyle="--", linewidth=0.9, zorder=1)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Stopping cutoff", fontsize=8.5)
        ax.grid(axis="y", color="#dce3eb", linewidth=0.65)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Modeled tokens/s", fontsize=8.5)
    axes[0].set_xticks([0.24, 0.30, 0.35, 0.40])
    axes[1].set_xticks([0.16, 0.20, 0.24, 0.29])
    axes[1].legend(frameon=False, ncols=2, loc="lower right", fontsize=8)
    with matplotlib.rc_context({"svg.hashsalt": "gpu-cutoffs"}):
        fig.savefig(HERE / "figures/gpu-cutoffs.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, validation, test = [load(split) for split in ("train", "validation", "test")]
    rng = np.random.default_rng(42)
    result = {"agreement": stratified_agreement(validation, test, rng),
              "policy_work": policy_comparison(train, validation, test, rng)}
    metrics_path = ROOT / "kaggle_results/interactive-fp16-verified/results/metrics.json"
    metrics = json.loads(metrics_path.read_text())
    costs = [entry["median_seconds"] for entry in metrics["calibration"]]
    result["cutoff_sweep"] = cutoff_sweep(validation, test, costs)
    (HERE / "gpu-trace-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    plot_agreement(result["agreement"])
    plot_cutoff_sweep(result["cutoff_sweep"])

