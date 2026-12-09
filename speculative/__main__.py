"""Run the speculative decoding experiment with `python -m speculative`."""

import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import platform
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .benchmark import Benchmark, summarize
from .policies import (
    ConfidenceThresholdPolicy, FirstConfidenceLengthPolicy, FixedPolicy, MatchedRandomPolicy, MovingAveragePolicy, NeuralPolicy,
    best_length, train_network,
)
from .sources import (
    DATASET_CONFIG, DATASET_ID, DATASET_REVISION, DRAFT_ID, DRAFT_REVISION, SPLITS, TARGET_ID,
    TARGET_REVISION, ToyModel, load_pythia_experiment, smoke_prompts,
)
from .traces import (
    atomic_write, fit_confidence_threshold, fit_first_confidence_lengths, iid_diagnostics, load_or_collect, oracle_throughput,
    prediction_metrics, replay, replay_confidence_threshold, survival_metrics,
)

EMA_ALPHAS = (0.05, 0.15, 0.30, 0.50, 0.75, 1.00)
LABELS = {
    "target_greedy": "Target-only greedy",
    "iid": "IID acceptance (fit on train)",
    "fixed": "Fixed length",
    "ema_validation": "EMA (validation-tuned)",
    "ema_test": "EMA (test-tuned, retrospective)",
    "hidden": "Hidden-state network",
    "confidence": "Confidence-only network",
    "matched_random": "Distribution-matched random",
    "hidden_overlap": "Hidden-state network with CUDA overlap",
    "first_confidence_length": "First-token confidence length table",
    "first_token_threshold": "First-token confidence threshold",
    "online_threshold": "Online confidence threshold",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--smoke", action="store_true", help="Run offline with tiny synthetic models and prompts.")
    preset.add_argument("--quick", action="store_true", help="Run a smaller experiment with the actual Pythia models.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--attention", choices=("sdpa", "eager", "eager_fp32_scores", "sdpa_math", "flash_attention_v1"), default="sdpa")
    parser.add_argument("--overlap-policy", action="store_true", help="Also benchmark the hidden network on a CUDA stream.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads.")
    for name in ("train-prompts", "validation-prompts", "test-prompts", "prompt-tokens",
                 "new-tokens", "max-draft", "epochs", "repeats", "calibration-prompts"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--width", type=int, default=64, help="Hidden width of each controller.")
    parser.add_argument("--hidden-dropout", type=float, default=0.0, help="Training dropout for the hidden-state predictor.")
    parser.add_argument("--online-stopping", action="store_true", help="Compare initial and online confidence thresholds.")
    parser.add_argument("--first-confidence-length", action="store_true",
                        help="Fit a validation lookup table mapping initial confidence to any draft length.")
    parser.add_argument("--greedy-aligned-traces", action="store_true",
                        help="Label draft matches against token-at-a-time greedy reference tokens.")
    parser.add_argument("--test-offset", type=int, default=0,
                        help="Skip this many test excerpts in the seeded sample.")
    parser.add_argument("--record-greedy-mismatches", action="store_true",
                        help="Finish timing and report exact-match counts even if a policy disagrees with greedy decoding.")
    args = parser.parse_args(argv)
    regular = (128, 32, 48, 48, 32, 8, 20, 3, 4)
    quick = (24, 8, 12, 32, 16, 4, 8, 2, 2)
    smoke = (12, 4, 6, 8, 12, 4, 8, 2, 2)
    names = ("train_prompts", "validation_prompts", "test_prompts", "prompt_tokens", "new_tokens",
             "max_draft", "epochs", "repeats", "calibration_prompts")
    for key, default in zip(names, smoke if args.smoke else quick if args.quick else regular):
        if getattr(args, key) is None:
            setattr(args, key, default)
    for key in (*names, "threads", "width"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive.")
    if args.test_offset < 0:
        parser.error("--test-offset must be nonnegative.")
    if args.new_tokens <= args.max_draft:
        parser.error("--new-tokens must exceed --max-draft.")
    if not 0 <= args.hidden_dropout < 1:
        parser.error("--hidden-dropout must be between 0 (inclusive) and 1 (exclusive).")
    if args.output is None:
        args.output = Path("results/smoke" if args.smoke else "results/quick" if args.quick else "results/pythia")
    return args


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        raise ValueError("CUDA is unavailable in this PyTorch environment.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this PyTorch environment.")
    return torch.device(requested)


def choose_ema(trace, costs, initial):
    results = {}
    for alpha in EMA_ALPHAS:
        def choose(_row, cap, state):
            value = initial if state is None else state
            return min(cap, max(1, int(value + 0.5)))

        def update(state, accepted):
            value = initial if state is None else state
            return value + alpha * (accepted - value)

        results[alpha] = replay(trace, costs, choose, update)["estimated_tokens_per_second"]
    return max(results, key=results.get), results


@torch.no_grad()
def replay_network(network, features, trace, cost_tensor):
    survival = network.survival(features)
    scores = {
        cap: best_length(survival, cost_tensor, cap).tolist()
        for cap in range(1, len(cost_tensor))
    }
    return replay(trace, cost_tensor.tolist(), lambda row, cap, _state: scores[cap][row])


def save_csv(path, rows):
    def write(path):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    atomic_write(path, write)


def make_report(result):
    settings = result["settings"]
    selection = result["selection"]
    timings = result["benchmark"]
    if result["greedy_token_equivalence"]:
        equivalence = "All timed completions matched target-only greedy decoding token for token."
    else:
        equivalence = "Some timed completions differed from target-only greedy decoding. See the exact-match counts below."
    lines = [
        "# Speculative decoding benchmark",
        "",
    ]
    if settings["smoke"]:
        lines.extend(["Offline smoke run with synthetic models and prompts. Timing is for workflow verification.", ""])
    lines.extend([
        f"Device `{settings['device']}` · precision `{settings['dtype']}` · "
        f"{settings['test_prompts']} test prompts · up to {settings['new_tokens']} new tokens per prompt · "
        f"{settings['repeats']} timing repeats.",
        "",
        f"Training selected fixed length **{selection['fixed_length']}**. "
        f"The validation-tuned EMA used α = **{selection['ema_validation_alpha']}**. "
        f"The retrospective EMA used α = **{selection['ema_test_alpha']}** after looking at test labels.",
        "",
        equivalence,
        "",
        "| Method | Tokens/s | vs. fixed | vs. target | Target calls per 100 tokens | Draft acceptance | Exact matches |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for method, metrics in timings.items():
        rate = metrics["draft_acceptance_rate"]
        acceptance = f"{rate:.1%}" if rate is not None else "—"
        lines.append(
            f"| {LABELS[method]} | {metrics['tokens_per_second']:.2f} | "
            f"{metrics['speedup_vs_fixed']:.3f}× | {metrics['speedup_vs_target']:.3f}× | "
            f"{metrics['target_calls_per_100_tokens']:.2f} | {acceptance} | "
            f"{metrics['greedy_matches']}/{metrics['completions']} |"
        )
    lines.extend([
        "", "Throughput is the median across repeats. Each repeat divides generated tokens by elapsed "
        "wall time, including prompt prefill and policy computation.", "",
        f"The hidden-state predictor used {settings['hidden_dropout']:.0%} dropout during training. "
        f"The test-trace hindsight oracle gains {result['oracle']['gain_vs_fixed']:.1%} over fixed length "
        "under calibrated round costs.", "",
        "## Acceptance-length prediction on the test split", "",
        "| Model | Mean true length | Mean predicted length | MAE | Survival Brier score |",
        "|---|---:|---:|---:|---:|",
    ])
    for method, metrics in result["predictions"]["test"].items():
        lines.append(
            f"| {LABELS[method]} | {metrics['mean_actual_accepted_length']:.3f} | "
            f"{metrics['mean_predicted_accepted_length']:.3f} | {metrics['expected_length_mae']:.3f} | "
            f"{metrics['survival_brier']:.4f} |"
        )
    quartiles = result["predictions"]["test"]["hidden"]["by_predicted_length_quartile"]
    lines.extend([
        "", "Mean accepted lengths across the hidden network's prediction quartiles, from low to high.",
        "", "| Prefixes | Mean predicted | Mean observed |", "|---:|---:|---:|",
    ])
    for entry in quartiles:
        lines.append(f"| {entry['prefixes']} | {entry['mean_prediction']:.3f} | {entry['mean_observed']:.3f} |")
    iid = result["iid"]["test"]
    lines.extend([
        "", "## Test acceptance and the IID model", "",
        f"The pooled conditional token acceptance rate was {iid['pooled_acceptance']:.1%}.", "",
        "| Prefix length | Observed survival | IID survival | Conditional acceptance |",
        "|---:|---:|---:|---:|",
    ])
    for index, (empirical, assumed, conditional) in enumerate(
        zip(iid["empirical_survival"], iid["iid_survival"], iid["conditional_acceptance"]), start=1
    ):
        risk = f"{conditional:.1%}" if conditional is not None else "—"
        lines.append(f"| {index} | {empirical:.1%} | {assumed:.1%} | {risk} |")
    return "\n".join(lines) + "\n"


def run(args):
    device = resolve_device(args.device)
    if args.overlap_policy and device.type != "cuda":
        raise ValueError("--overlap-policy requires a CUDA device.")
    if not args.smoke and device.type == "cpu" and args.dtype != "float32":
        raise ValueError("Use --dtype float32 for the CPU benchmark.")
    torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    counts = {split: getattr(args, f"{split}_prompts") for split in SPLITS}
    counts["test"] += args.test_offset
    output = args.output
    if args.smoke:
        draft, target = ToyModel(True, device), ToyModel(False, device)
        eos = 0
        prompts = smoke_prompts(counts, args.prompt_tokens, args.seed)
        sources = {"draft": "toy-draft", "target": "toy-target", "dataset": "synthetic"}
    else:
        print(f"Preparing Pythia and WikiText on {device}", flush=True)
        draft, target, prompts, eos = load_pythia_experiment(
            device, getattr(torch, args.dtype), "sdpa" if args.attention == "sdpa_math" else args.attention,
            counts, args.prompt_tokens,
            args.seed, args.new_tokens, args.max_draft,
        )
        sources = {
            "draft": DRAFT_ID, "draft_revision": DRAFT_REVISION, "target": TARGET_ID,
            "target_revision": TARGET_REVISION, "dataset": DATASET_ID, "dataset_config": DATASET_CONFIG,
            "dataset_revision": DATASET_REVISION,
        }

    prompts["test"] = prompts["test"][args.test_offset:]
    fp16_controllers = device.type == "cuda" and args.dtype == "float16"
    controller_train_device = device if fp16_controllers else torch.device("cpu")
    settings = vars(args).copy()
    settings.update({
        "device": str(device), "torch": str(torch.__version__), "platform": platform.platform(),
        "cuda_device": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "controller_training_device": str(controller_train_device),
        "controller_training_dtype": "float32",
        "controller_inference_dtype": "float16" if fp16_controllers else "float32",
        "output": str(output),
    })
    fingerprint = {**sources, **{key: settings[key] for key in ("device", "dtype", "attention", "torch", "cuda_device")}}
    traces = {}
    for split in SPLITS:
        print(f"Preparing {split} traces for {counts[split]} prompts", flush=True)
        traces[split] = load_or_collect(
            output / "traces" / f"{split}.pt", fingerprint, target, draft,
            prompts[split], eos, args.new_tokens, args.max_draft,
            record_confidence=(args.online_stopping or args.first_confidence_length) and split != "train",
            greedy_aligned=args.greedy_aligned_traces,
        )

    benchmark = Benchmark(target, draft, device, eos, args.new_tokens, args.max_draft)
    print("Generating independent target-only references for the test prompts", flush=True)
    references = benchmark.greedy_references(prompts["test"])
    trace_matches = sum(actual == reference for actual, reference in zip(traces["test"]["completions"], references))
    print(f"Saved test trace completions matching the target-only reference: {trace_matches}/{len(references)}",
          flush=True)
    if args.greedy_aligned_traces:
        for split, actual in traces.items():
            for feature in ("hidden", "confidence", "draft_confidence"):
                if feature in actual and not torch.isfinite(actual[feature]).all():
                    raise RuntimeError(f"Nonfinite {split} trace features in {feature} before training")
            expected = references if split == "test" else benchmark.greedy_references(prompts[split])
            matches = sum(a == b for a, b in zip(actual["completions"], expected))
            print(f"Independent greedy reference matches for {split}: {matches}/{len(expected)}", flush=True)
            if matches != len(expected):
                raise RuntimeError(f"Greedy-aligned {split} traces failed the independent reference check")
    print("Calibrating decoding round costs on training prompts", flush=True)
    calibration = benchmark.calibrate(prompts["train"][:args.calibration_prompts])
    costs = [row["median_seconds"] for row in calibration]
    cost_tensor = torch.tensor(costs)
    fixed_scores = {
        k: replay(traces["train"], costs, lambda _row, cap, _state: min(k, cap))["estimated_tokens_per_second"]
        for k in range(1, args.max_draft + 1)
    }
    fixed = max(fixed_scores, key=fixed_scores.get)
    initial_ema = traces["train"]["accepted"].float().mean().item()
    alpha_validation, alpha_validation_scores = choose_ema(traces["validation"], costs, initial_ema)
    alpha_test, alpha_test_scores = choose_ema(traces["test"], costs, initial_ema)

    networks, training, predictions = {}, {}, {split: {} for split in ("validation", "test")}
    for feature in ("hidden", "confidence"):
        print(f"Training {feature} length network in float32 on {controller_train_device}", flush=True)
        train, validation = traces["train"], traces["validation"]
        network, history = train_network(
            train[feature], train["accepted"], validation[feature], validation["accepted"],
            max_draft=args.max_draft, width=args.width, epochs=args.epochs, seed=args.seed,
            device=controller_train_device,
            dropout=args.hidden_dropout if feature == "hidden" else 0.0,
            log_progress=True,
        )
        best = min(history, key=lambda epoch: epoch["validation_nll"])
        print(f"Selected {feature} epoch {best['epoch']} (validation NLL {best['validation_nll']:.6f})",
              flush=True)
        if fp16_controllers:
            network.half()
            print(f"Converted {feature} controller weights to float16 for inference", flush=True)
        training[feature] = history
        for split in predictions:
            trace = traces[split]
            predictions[split][feature] = prediction_metrics(network, trace[feature], trace["accepted"], cost_tensor)
        networks[feature] = network

    iid = {split: iid_diagnostics(trace, args.max_draft) for split, trace in traces.items()}
    iid_survival = torch.tensor(iid["train"]["iid_survival"]).unsqueeze(0)
    for split in predictions:
        labels = traces[split]["accepted"]
        predictions[split]["iid"] = survival_metrics(iid_survival.expand(len(labels), -1), labels)

    test = traces["test"]
    replayed = replay_network(networks["hidden"], test["hidden"], test, cost_tensor)
    matched_counts = replayed["length_counts_by_cap"] or {args.max_draft: {fixed: 1}}
    checkpoint = {
        "max_draft": args.max_draft, "width": args.width, "hidden_dropout": args.hidden_dropout,
        "cost_seconds": costs, "sources": sources,
        "features": {feature: model.mean.numel() for feature, model in networks.items()},
        "networks": {feature: model.state_dict() for feature, model in networks.items()},
    }
    atomic_write(output / "controllers.pt", lambda path: torch.save(checkpoint, path))

    for model in networks.values():
        model.to(device)
    runtime_costs = cost_tensor.to(device)
    neural_hidden = NeuralPolicy(networks["hidden"], runtime_costs)
    neural_confidence = NeuralPolicy(networks["confidence"], runtime_costs, use_confidence=True)
    methods = {
        "target_greedy": lambda _rng: None,
        "fixed": lambda _rng: FixedPolicy(fixed),
        "ema_validation": lambda _rng: MovingAveragePolicy(alpha_validation, initial_ema),
        "ema_test": lambda _rng: MovingAveragePolicy(alpha_test, initial_ema),
        "hidden": lambda _rng: neural_hidden,
        "confidence": lambda _rng: neural_confidence,
        "matched_random": lambda rng: MatchedRandomPolicy(matched_counts, rng),
    }
    if args.overlap_policy:
        overlap = NeuralPolicy(networks["hidden"], runtime_costs, overlap=True)
        methods["hidden_overlap"] = lambda _rng: overlap
    thresholds = {}
    if args.online_stopping:
        for name, online in (("first_token_threshold", False), ("online_threshold", True)):
            threshold, scores = fit_confidence_threshold(traces["validation"], costs, online=online)
            thresholds[name] = {
                "threshold": threshold,
                "validation_replay_scores": scores,
                "test_replay_tokens_per_second": replay_confidence_threshold(test, costs, threshold, online=online),
            }
            print(f"{LABELS[name]} selected on validation: {threshold:.2f}", flush=True)
            policy = ConfidenceThresholdPolicy(threshold, online=online)
            methods[name] = lambda _rng, policy=policy: policy

    first_confidence_table = None
    if args.first_confidence_length:
        boundaries, lengths, score = fit_first_confidence_lengths(traces["validation"], costs, fixed)
        first_confidence_table = {"boundaries": boundaries, "lengths": lengths,
                                  "validation_replay_tokens_per_second": score}
        policy = FirstConfidenceLengthPolicy(boundaries, lengths)
        methods["first_confidence_length"] = lambda _rng: policy
        print(f"First-confidence validation lengths (low to high confidence): {lengths}", flush=True)

    oracle_rate = oracle_throughput(test, costs)
    fixed_replay_rate = replay(test, costs, lambda row, cap, state: min(cap, fixed))["estimated_tokens_per_second"]

    rows, histograms = benchmark.run(
        prompts["test"], references, prompts["train"][0], methods, args.repeats, args.seed,
        record_mismatches=args.record_greedy_mismatches,
    )
    result = {
        "settings": settings, "sources": sources, "calibration": calibration,
        "trace_sizes": {split: len(trace["accepted"]) for split, trace in traces.items()},
        "selection": {
            "fixed_length": fixed, "fixed_train_scores": fixed_scores, "ema_initial_length": initial_ema,
            "ema_validation_alpha": alpha_validation, "ema_validation_scores": alpha_validation_scores,
            "ema_test_alpha": alpha_test, "ema_test_scores": alpha_test_scores,
        },
        "matched_random_counts_by_cap": matched_counts, "training": training, "predictions": predictions,
        "confidence_thresholds": thresholds,
        "first_confidence_length": first_confidence_table,
        "oracle": {"tokens_per_second": oracle_rate, "fixed_replay_tokens_per_second": fixed_replay_rate,
                   "gain_vs_fixed": oracle_rate / fixed_replay_rate - 1},
        "iid": iid,
        "greedy_token_equivalence": all(row["greedy_match"] for row in rows),
        "trace_greedy_matches": trace_matches,
        "benchmark": summarize(rows, histograms, methods, args.repeats),
    }
    atomic_write(output / "metrics.json", lambda path: path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8"))
    save_csv(output / "timings.csv", rows)
    atomic_write(output / "report.md", lambda path: path.write_text(make_report(result), encoding="utf-8"))
    print(f"Report written to {output / 'report.md'}", flush=True)


def main():
    try:
        args = parse_args()
        with sdpa_kernel(SDPBackend.MATH) if args.attention == "sdpa_math" else nullcontext():
            run(args)
    except ModuleNotFoundError as error:
        sys.exit(f"{error}. Install dependencies with python -m pip install -r requirements.txt.")
    except (ValueError, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
