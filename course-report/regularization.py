"""Compare dropout and compute hindsight bounds using the saved CPU traces."""

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from speculative.policies import train_network
from speculative.traces import oracle_throughput, replay

RUN = ROOT / "results" / "pythia"


def main():
    torch.set_num_threads(2)
    metrics = json.loads((RUN / "metrics.json").read_text())
    settings = metrics["settings"]
    train, validation, test = (
        torch.load(RUN / "traces" / f"{split}.pt", weights_only=True)["trace"]
        for split in ("train", "validation", "test")
    )
    costs = [entry["median_seconds"] for entry in metrics["calibration"]]
    seeds = [42, 43, 44]
    result = {"oracle": [], "training": {}}
    for factor in (0.5, 1.0, 2.0):
        scaled = [costs[0]] + [costs[1] + factor * (cost - costs[1]) for cost in costs[1:]]

        def fixed_rate(trace, length):
            return replay(trace, scaled, lambda row, cap, state: min(cap, length))["estimated_tokens_per_second"]

        fixed = max(range(1, len(costs)), key=lambda k: fixed_rate(train, k))
        baseline = fixed_rate(test, fixed)
        bound = oracle_throughput(test, scaled)
        result["oracle"].append({
            "extra_cost_factor": factor, "fixed_length": fixed, "fixed_tokens_per_second": baseline,
            "oracle_tokens_per_second": bound, "gain_vs_fixed": bound / baseline - 1,
        })

    for feature in ("hidden", "confidence"):
        runs = []
        for seed in seeds:
            for dropout in (0.0, 0.25, 0.5):
                _, history = train_network(
                    train[feature], train["accepted"], validation[feature], validation["accepted"],
                    max_draft=settings["max_draft"], width=settings["width"], epochs=settings["epochs"],
                    seed=seed, dropout=dropout,
                )
                best = min(history, key=lambda row: row["validation_nll"])
                runs.append({"seed": seed, "dropout": dropout, "best": best, "last": history[-1]})
        result["training"][feature] = runs
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
