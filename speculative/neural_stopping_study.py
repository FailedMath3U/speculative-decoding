"""Compare the saved hidden-state predictor once per round and once per draft step."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .__main__ import save_csv
from .benchmark import Benchmark, summarize
from .policies import FixedPolicy, LengthNetwork, NeuralPolicy, OnlineNeuralPolicy
from .sources import load_pythia_experiment
from .traces import atomic_write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()

    start = perf_counter()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    checkpoint = torch.load(options.checkpoint, map_location=device, weights_only=True)
    max_draft = checkpoint["max_draft"]
    width, budget, excerpts, offset, seed = 48, 32, 24, 96, 42
    counts = {"train": 128, "validation": 32, "test": offset + excerpts}
    draft, target, splits, eos = load_pythia_experiment(
        device, torch.float32, "sdpa", counts, width, seed, budget, max_draft,
    )
    network = LengthNetwork(checkpoint["features"]["hidden"], checkpoint["width"], max_draft).eval()
    network.load_state_dict(checkpoint["networks"]["hidden"])
    benchmark = Benchmark(target, draft, device, eos, budget, max_draft)
    print("Calibrating CPU round costs on four training excerpts", flush=True)
    calibration = benchmark.calibrate(splits["train"][:4])
    costs = torch.tensor([row["median_seconds"] for row in calibration])
    prompts = splits["test"][offset:]
    references = benchmark.greedy_references(prompts)
    methods = {
        "target_greedy": lambda _: None,
        "fixed": lambda _: FixedPolicy(3),
        "neural_once_per_round": lambda _: NeuralPolicy(network, costs),
        "neural_every_draft_step": lambda _: OnlineNeuralPolicy(network, costs),
    }
    rows, histograms = benchmark.run(prompts, references, splits["train"][0], methods, 1, seed, record_mismatches=True)
    result = {
        "settings": {
            "device": "cpu", "dtype": "float32", "attention": "sdpa", "seed": seed,
            "test_excerpts": excerpts, "test_offset": offset, "prompt_tokens": width, "new_tokens": budget,
            "max_draft": max_draft, "fixed_length": 3, "checkpoint": str(options.checkpoint),
        },
        "calibration": calibration,
        "benchmark": summarize(rows, histograms, methods, 1),
        "greedy_token_equivalence": all(row["greedy_match"] for row in rows),
        "elapsed_seconds": perf_counter() - start,
    }
    save_csv(options.output / "timings.csv", rows)
    atomic_write(options.output / "metrics.json", lambda path: path.write_text(json.dumps(result, indent=2) + "\n"))
    for method, metrics in result["benchmark"].items():
        print(f"{method}: {metrics['tokens_per_second']:.2f} tokens/s, "
              f"{metrics['greedy_matches']}/{metrics['completions']} exact matches", flush=True)


if __name__ == "__main__":
    main()
