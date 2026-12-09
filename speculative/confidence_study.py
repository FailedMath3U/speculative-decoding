"""Compare online confidence cutoffs on WikiText-103 training excerpts."""

import argparse
import json
from math import log
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .__main__ import resolve_device, save_csv
from .benchmark import Benchmark, summarize
from .policies import ConfidenceThresholdPolicy, FixedPolicy
from .sources import (
    DATASET_CONFIG, DATASET_ID, DATASET_REVISION, DRAFT_ID, DRAFT_REVISION,
    TARGET_ID, TARGET_REVISION, ToyModel, load_pythia_experiment, smoke_prompts,
)
from .traces import atomic_write, load_or_collect, replay

SCORES = ("last_token", "product", "geometric_mean")
PRIOR_CUTOFFS = {"last_token": 0.31, "product": 0.24}
CUTOFFS = tuple(step / 100 for step in range(1, 100))


def sweep(trace, costs):
    confidence = trace["draft_confidence"]
    log_product = confidence.double().log().cumsum(dim=1)
    positions = torch.arange(1, confidence.shape[1] + 1)
    scores = {
        "last_token": confidence,
        "product": log_product,
        "geometric_mean": log_product / positions,
    }
    curves = {}
    for name, scores_by_depth in scores.items():
        curve = {}
        for cutoff in CUTOFFS:
            limit = cutoff if name == "last_token" else log(cutoff)
            lengths = torch.where(scores_by_depth < limit, positions, positions[-1]).amin(dim=1).tolist()
            curve[cutoff] = replay(trace, costs, lambda row, cap, _: min(lengths[row], cap))[
                "estimated_tokens_per_second"
            ]
        curves[name] = curve
    return curves


def paired_comparisons(rows, methods, *, pairs=None):
    if pairs is None:
        pairs = [("product", "last_token"), ("geometric_mean", "last_token"),
                 ("geometric_mean", "product")]
        prior_last = "prior_last_token" if "prior_last_token" in methods else "last_token"
        prior_product = "prior_product" if "prior_product" in methods else "product"
        if (prior_product, prior_last) not in pairs:
            pairs.append((prior_product, prior_last))
    prompt_ids = sorted({row["prompt_id"] for row in rows})
    counts = {method: np.zeros((len(prompt_ids), 2)) for method in methods}
    matched = np.ones(len(prompt_ids), dtype=bool)
    for row in rows:
        i = row["prompt_id"]
        counts[row["method"]][i] += (row["generated_tokens"], row["seconds"])
        matched[i] &= row["greedy_match"]

    comparisons = {}
    for label, included in (
        ("all_excerpts", np.arange(len(prompt_ids))),
        ("all_methods_matched_greedy", np.flatnonzero(matched)),
    ):
        if len(included) == 0:
            comparisons[label] = {"excerpts": 0}
            continue
        rng = np.random.default_rng(42)
        sampled = rng.choice(included, size=(20_000, len(included)), replace=True)
        rates = {}
        bootstrap = {}
        for method, values in counts.items():
            tokens, seconds = values[included].sum(axis=0)
            rates[method] = tokens / seconds
            tokens, seconds = values[sampled].sum(axis=1).T
            bootstrap[method] = tokens / seconds
        comparisons[label] = {
            "excerpts": len(included), "pooled_tokens_per_second": rates,
            "differences": {
                f"{a}_vs_{b}": {
                    "percent": 100 * (rates[a] / rates[b] - 1),
                    "ci95_percent": np.percentile(100 * (bootstrap[a] / bootstrap[b] - 1), [2.5, 97.5]).tolist(),
                }
                for a, b in pairs
            },
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Check the workflow with offline CPU toy models.")
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(4)
    seed, repeats, width, budget, max_draft = 42, 2, 48, 32, 8
    counts = {"train": 128, "validation": 0, "test": 0}
    device = resolve_device("cpu" if args.smoke else "cuda")
    dtype = torch.float32 if args.smoke else torch.float16
    sources = {
        "draft": DRAFT_ID, "draft_revision": DRAFT_REVISION, "target": TARGET_ID,
        "target_revision": TARGET_REVISION, "dataset": DATASET_ID,
        "dataset_config": DATASET_CONFIG, "dataset_revision": DATASET_REVISION,
    }
    if args.smoke:
        counts["train"], width, budget, max_draft = 6, 8, 12, 4
        sources = {"draft": "toy-draft", "target": "toy-target", "dataset": "synthetic"}
        draft, target = ToyModel(True, device), ToyModel(False, device)
        prompts, eos = smoke_prompts(counts, width, seed)["train"], 0
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        draft, target, splits, eos = load_pythia_experiment(
            device, dtype, "sdpa", counts, width, seed, budget, max_draft,
        )
        prompts = splits["train"]

    settings = {
        "split": "train", "excerpts": len(prompts), "prompt_tokens": width, "new_tokens": budget,
        "max_draft": max_draft, "seed": seed, "repeats": repeats, "device": str(device),
        "dtype": str(dtype).removeprefix("torch."), "attention": "sdpa", "torch": str(torch.__version__),
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    benchmark = Benchmark(target, draft, device, eos, budget, max_draft)
    print(f"Collecting online confidence and greedy agreement on {len(prompts)} training excerpts", flush=True)
    trace = load_or_collect(
        args.output / "traces/train.pt", {**sources, **settings}, target, draft,
        prompts, eos, budget, max_draft, record_confidence=True, greedy_aligned=True,
    )
    if not torch.isfinite(trace["draft_confidence"]).all():
        raise RuntimeError("Nonfinite draft confidence in the training trace")
    references = benchmark.greedy_references(prompts)
    if references != trace["completions"]:
        raise RuntimeError("Training traces differed from the independent greedy references")
    print("Calibrating GPU round costs" if not args.smoke else "Calibrating toy round costs", flush=True)
    calibration = benchmark.calibrate(prompts[:4])
    costs = [row["median_seconds"] for row in calibration]
    fixed_scores = {
        length: replay(trace, costs, lambda _row, cap, _: min(length, cap))["estimated_tokens_per_second"]
        for length in range(1, max_draft + 1)
    }
    fixed = max(fixed_scores, key=fixed_scores.get)
    curves = sweep(trace, costs)
    selected = {name: max(curve, key=curve.get) for name, curve in curves.items()}
    timed = {name: {"score": name, "cutoff": cutoff} for name, cutoff in selected.items()}
    for name, cutoff in PRIOR_CUTOFFS.items():
        if cutoff != selected[name]:
            timed[f"prior_{name}"] = {"score": name, "cutoff": cutoff}
    methods = {"target_greedy": lambda _: None, "fixed": lambda _: FixedPolicy(fixed)}
    for method, config in timed.items():
        methods[method] = lambda _, config=config: ConfidenceThresholdPolicy(
            config["cutoff"], online=True, score=config["score"],
        )
    print(f"Fixed length {fixed}. Confidence cutoffs for GPU timing {timed}", flush=True)
    rows, histograms = benchmark.run(prompts, references, prompts[0], methods, repeats, seed, record_mismatches=True)
    result = {
        "settings": settings, "sources": sources, "calibration": calibration, "fixed_length": fixed,
        "fixed_train_replay": fixed_scores, "cutoff_train_replay": curves,
        "selected_train_cutoffs": selected, "previous_validation_cutoffs": PRIOR_CUTOFFS,
        "timed_confidence_policies": timed,
        "greedy_token_equivalence": all(row["greedy_match"] for row in rows),
        "benchmark": summarize(rows, histograms, methods, repeats),
        "paired_comparisons": paired_comparisons(rows, methods),
        "elapsed_seconds": perf_counter() - start,
    }
    save_csv(args.output / "timings.csv", rows)
    atomic_write(args.output / "metrics.json", lambda path: path.write_text(json.dumps(result, indent=2) + "\n"))
    for method, metrics in result["benchmark"].items():
        print(f"{method}: {metrics['tokens_per_second']:.2f} tokens/s, "
              f"{metrics['greedy_matches']}/{metrics['completions']} exact matches", flush=True)


if __name__ == "__main__":
    main()
