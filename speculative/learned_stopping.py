"""Train and benchmark a logistic stopping head over the frozen length predictor."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .__main__ import resolve_device, save_csv
from .benchmark import Benchmark, summarize
from .confidence_study import paired_comparisons
from .policies import FixedPolicy, LengthNetwork, NeuralPolicy, OnlineNeuralPolicy
from .sources import load_pythia_experiment
from .traces import atomic_write, collect_trace, replay


def stopping_features(two_matches, earlier_survival, depth):
    return torch.stack(
        (two_matches.clamp_min(1e-8).log(), earlier_survival.clamp_min(1e-8).log(), depth),
        dim=-1,
    )


class StoppingPolicy(NeuralPolicy):
    online = True

    def __init__(self, network, costs, cutoff, head=None):
        super().__init__(network, costs)
        self.cutoff = cutoff
        self.head = head

    def choose(self, hidden, logits, cap):
        self.earlier_survival = hidden.new_ones((), dtype=torch.float32)
        self.depth = 0
        return cap

    def should_stop(self, logits, *, hidden):
        self.depth += 1
        survival = self._survival(hidden, logits)
        earlier = self.earlier_survival
        self.earlier_survival = earlier * survival[0]
        if self.head is None:
            probability = earlier * survival[1]
        else:
            features = stopping_features(survival[1], earlier, survival.new_full((), self.depth))
            probability = self.head(features).squeeze(-1).sigmoid()
        return bool(probability < self.cutoff)


@torch.no_grad()
def decision_examples(trace, network, device):
    # Each hidden state produced the guess at its column. The last guess never
    # requires a stopping decision because the round has reached its draft cap.
    hidden = trace["draft_hidden"][:, :-1].to(device)
    survival = network(hidden).sigmoid()[..., :2]
    one, two = survival[..., 0], survival.prod(dim=-1)
    earlier = torch.cat((torch.ones_like(one[:, :1]), one[:, :-1].cumprod(dim=1)), dim=1)
    depth = torch.arange(1, hidden.shape[1] + 1, device=device)
    x = stopping_features(two, earlier, depth.expand_as(two))
    labels = (trace["accepted"].to(device)[:, None] > depth).float()
    positions = torch.cat([torch.arange(len(completion)) for completion in trace["completions"]]).to(device)
    eligible = positions[:, None] + depth + 1 < trace["budget"]
    if not torch.isfinite(x).all():
        raise RuntimeError("Nonfinite features from the frozen length network")
    return x, labels, eligible, earlier * two


def train_head(features, labels):
    head = nn.Linear(features.shape[-1], 1, device=features.device)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(head(features).squeeze(-1), labels)
        loss = loss + 1e-4 * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return head.eval().requires_grad_(False)


def tune_cutoff(trace, costs, probabilities):
    depths = torch.arange(1, probabilities.shape[1] + 1)
    max_draft = probabilities.shape[1] + 1
    scores = {}
    for step in range(101):
        cutoff = step / 100
        lengths = torch.where(probabilities < cutoff, depths, max_draft).amin(dim=1).tolist()
        scores[cutoff] = replay(trace, costs, lambda row, cap, _: min(cap, lengths[row]))[
            "estimated_tokens_per_second"
        ]
    return max(scores, key=scores.get), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(4)
    device = resolve_device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weights = checkpoint["networks"]["hidden"]
    if any(t.dtype != torch.float16 for t in weights.values() if t.is_floating_point()):
        raise ValueError("Expected an FP16 hidden-state checkpoint")
    max_draft = checkpoint["max_draft"]
    width, budget, excerpts, offset, seed, repeats = 48, 32, 24, 120, 42, 2
    if not 2 <= max_draft < budget:
        raise ValueError("The checkpoint draft cap must be between 2 and 31")
    counts = {"train": 128, "validation": 32, "test": offset + excerpts}
    draft, target, splits, eos = load_pythia_experiment(
        device, torch.float16, "sdpa", counts, width, seed, budget, max_draft,
    )
    splits["test"] = splits["test"][offset:]
    network = LengthNetwork(checkpoint["features"]["hidden"], checkpoint["width"], max_draft)
    network.to(device=device, dtype=torch.float16).eval().requires_grad_(False)
    network.load_state_dict(weights)
    benchmark = Benchmark(target, draft, device, eos, budget, max_draft)
    traces, examples = {}, {}
    for split, prompts in splits.items():
        print(f"Collecting {split} trajectories on {len(prompts)} excerpts", flush=True)
        trace = collect_trace(target, draft, prompts, eos, budget, max_draft,
                              greedy_aligned=True, record_draft_hidden=True)
        examples[split] = decision_examples(trace, network, device)
        del trace["draft_hidden"]
        traces[split] = trace

    features, labels, eligible, _ = examples["train"]
    head = train_head(features[eligible], labels[eligible])
    prediction = {}
    probabilities = {}
    for split, (features, labels, eligible, product) in examples.items():
        learned = head(features).squeeze(-1).sigmoid()
        if not torch.isfinite(learned).all():
            raise RuntimeError("Nonfinite predictions from the stopping head")
        prediction[split] = {
            "decisions": int(eligible.sum().item()),
            "frozen_product_brier": float((product[eligible] - labels[eligible]).square().mean()),
            "learned_brier": float((learned[eligible] - labels[eligible]).square().mean()),
        }
        if split == "validation":
            probabilities = {"frozen_product": product.cpu(), "learned_stopping": learned.cpu()}

    print("Calibrating round costs and selecting stopping cutoffs on validation", flush=True)
    calibration = benchmark.calibrate(splits["train"][:4])
    costs = [row["median_seconds"] for row in calibration]
    cost_tensor = torch.tensor(costs, device=device)
    tuned = {
        name: tune_cutoff(traces["validation"], costs, probability)
        for name, probability in probabilities.items()
    }
    cutoffs = {name: value[0] for name, value in tuned.items()}
    fixed = max(
        range(1, max_draft + 1),
        key=lambda k: replay(traces["train"], costs, lambda _, cap, __: min(k, cap))[
            "estimated_tokens_per_second"
        ],
    )
    methods = {
        "target_greedy": lambda _: None,
        "fixed": lambda _: FixedPolicy(fixed),
        "neural_every_draft_step": lambda _: OnlineNeuralPolicy(network, cost_tensor),
        "frozen_product": lambda _: StoppingPolicy(network, cost_tensor, cutoffs["frozen_product"]),
        "learned_stopping": lambda _: StoppingPolicy(network, cost_tensor, cutoffs["learned_stopping"], head),
    }
    print(f"Validation cutoffs {cutoffs}; fixed length {fixed}", flush=True)
    prompts = splits["test"]
    references = benchmark.greedy_references(prompts)
    if references != traces["test"]["completions"]:
        raise RuntimeError("Test trace completions differ from the scalar greedy references")
    rows, histograms = benchmark.run(
        prompts, references, splits["train"][0], methods, repeats, seed, record_mismatches=True,
    )
    result = {
        "settings": {
            "device": str(device), "cuda_device": torch.cuda.get_device_name(device), "dtype": "float16",
            "stopping_head_dtype": "float32", "attention": "sdpa", "seed": seed,
            "train_excerpts": counts["train"], "validation_excerpts": counts["validation"],
            "test_excerpts": excerpts, "test_offset": offset, "prompt_tokens": width,
            "new_tokens": budget, "max_draft": max_draft, "repeats": repeats,
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        },
        "calibration": calibration, "fixed_length": fixed, "cutoffs": cutoffs,
        "validation_replay": {name: value[1] for name, value in tuned.items()},
        "prediction": prediction, "benchmark": summarize(rows, histograms, methods, repeats),
        "paired_comparisons": paired_comparisons(rows, methods, pairs=[
            ("learned_stopping", "neural_every_draft_step"), ("learned_stopping", "frozen_product"),
        ]),
        "greedy_token_equivalence": all(row["greedy_match"] for row in rows),
        "elapsed_seconds": perf_counter() - started,
    }
    save_csv(args.output / "timings.csv", rows)
    stopping_head = {"head": head.cpu().state_dict(), "cutoff": cutoffs["learned_stopping"]}
    atomic_write(args.output / "stopping_head.pt", lambda path: torch.save(stopping_head, path))
    atomic_write(args.output / "metrics.json", lambda path: path.write_text(json.dumps(result, indent=2) + "\n"))
    for name, stats in result["benchmark"].items():
        print(f"{name}: {stats['tokens_per_second']:.2f} tokens/s, "
              f"{stats['greedy_matches']}/{stats['completions']} exact matches", flush=True)


if __name__ == "__main__":
    main()
