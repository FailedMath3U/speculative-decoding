"""Replay the original ratio and two validation-calibrated surplus rules."""

import json

import numpy as np
import torch

from analyze import RUN, load_trace, throughput
from speculative.policies import LengthNetwork
from speculative.traces import replay


def predicted_tokens(network, trace, name):
    survival = network.survival(trace[name]).numpy()
    expected = np.column_stack((np.ones(len(survival)), 1 + np.cumsum(survival, axis=1)))
    positions = np.concatenate([np.arange(len(prompt)) for prompt in trace["completions"]])
    caps = np.minimum(survival.shape[1], trace["budget"] - positions - 1)
    lengths = np.arange(expected.shape[1])
    feasible = (lengths <= caps[:, None]) & ((lengths > 0) | (caps[:, None] == 0))
    return np.where(feasible, expected, -np.inf), caps


def fit_rate(expected, costs):
    # Dinkelbach's update with each validation prefix given equal weight.
    # Capped end-of-budget states have just the forced zero-draft action.
    rows = np.arange(len(expected))
    rate = 0.0
    for _ in range(100):
        choices = (expected - rate * costs).argmax(axis=1)
        next_rate = expected[rows, choices].sum() / costs[choices].sum()
        if abs(next_rate - rate) < 1e-10:
            return float(next_rate)
        rate = next_rate
    raise RuntimeError("Rate did not converge")


def prompt_times(trace, costs, choices):
    durations = []
    offset = 0
    for completion in trace["completions"]:
        size = len(completion)
        part = {"completions": [completion], "budget": trace["budget"],
                "accepted": trace["accepted"][offset:offset + size]}
        result = replay(part, costs, lambda row, cap, state: int(choices[offset + row]))
        durations.append(size / result["estimated_tokens_per_second"])
        offset += size
    return np.array(durations)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    train, validation, test = [load_trace(split) for split in ("train", "validation", "test")]
    metrics = json.loads((RUN / "metrics.json").read_text())
    original = np.array([row["median_seconds"] for row in metrics["calibration"]])
    checkpoint = torch.load(RUN / "controllers.pt", map_location="cpu", weights_only=True)
    predictions = {}
    for name, weights in checkpoint["networks"].items():
        network = LengthNetwork(checkpoint["features"][name], checkpoint["width"], checkpoint["max_draft"])
        network.to(dtype=weights["layers.0.weight"].dtype).load_state_dict(weights)
        network.eval()
        predictions[name] = [predicted_tokens(network, trace, name) for trace in (validation, test)]

    prompt_count = len(test["completions"])
    boot = np.random.default_rng(42).integers(prompt_count, size=(10000, prompt_count))
    test_tokens = sum(map(len, test["completions"]))
    results = []
    for factor in (0.5, 1.0, 2.0):
        costs = original.copy()
        costs[1:] = original[1] + factor * (original[1:] - original[1])
        fixed = max(range(1, len(costs)), key=lambda k: throughput(
            train, costs, lambda row, cap, state: min(k, cap)))
        fixed_rate = throughput(test, costs, lambda row, cap, state: min(fixed, cap))
        for name, ((val_expected, _), (expected, caps)) in predictions.items():
            price = fit_rate(val_expected, costs)
            # Sensitivity check: choose a price by realized validation trajectory speed.
            # Center the grid on the predicted rate, preferring that value on ties.
            multipliers = sorted(np.linspace(0.5, 1.5, 21), key=lambda m: abs(m - 1))

            def validation_speed(multiplier):
                choices = (val_expected - multiplier * price * costs).argmax(axis=1)
                return throughput(validation, costs, lambda row, cap, state: int(choices[row]))

            tuned = price * max(multipliers, key=validation_speed)
            local = (expected / costs).argmax(axis=1)
            local_times = prompt_times(test, costs, local)
            local_rate = test_tokens / local_times.sum()
            result = {"extra_cost_factor": factor, "predictor": name, "fixed_length": fixed,
                      "local_gain_vs_fixed_pct": 100 * (local_rate / fixed_rate - 1)}
            for label, rate in (("renewal", price), ("replay_tuned", tuned)):
                choices = (expected - rate * costs).argmax(axis=1)
                durations = prompt_times(test, costs, choices)
                speed = test_tokens / durations.sum()
                relative_gains = 100 * (local_times[boot].sum(axis=1) / durations[boot].sum(axis=1) - 1)
                # Compare both actions at the same uncapped prefixes, even when replay skips some.
                full = np.flatnonzero(caps == len(costs) - 1)
                quartiles = np.array_split(full[np.argsort(expected[full, -1], kind="stable")], 4)
                result[label] = {
                    "rate_tokens_per_second": rate, "test_replay_tokens_per_second": speed,
                    "gain_vs_fixed_pct": 100 * (speed / fixed_rate - 1),
                    "gain_vs_local_pct": 100 * (speed / local_rate - 1),
                    "gain_vs_local_bootstrap_95_pct": np.percentile(relative_gains, [2.5, 97.5]).tolist(),
                    "uncapped_prefixes_by_predicted_agreement_quartile": [
                        {"prefixes": len(q), "local_mean_length": float(local[q].mean()),
                         "surplus_mean_length": float(choices[q].mean()),
                         "choices_changed": int(np.sum(choices[q] != local[q]))}
                        for q in quartiles
                    ],
                }
            results.append(result)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
