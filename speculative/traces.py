"""Counterfactual labels on every prefix along the target's greedy trajectory."""

from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Callable

import torch

from .decoding import DecodeSession, generate
from .policies import FixedPolicy, confidence_features


def atomic_write(path: Path, write: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@torch.no_grad()
def collect_trace(target, draft, prompts, eos, new_tokens, max_draft, *, record_confidence=False,
                  greedy_aligned=False, record_draft_hidden=False):
    hidden, confidence, accepted, completions = [], [], [], []
    draft_confidence = []
    draft_hidden = []
    policy = FixedPolicy(max_draft)
    for prompt in prompts:
        session = DecodeSession(target, draft, prompt, eos)
        # Include enough reference tokens to label full drafts near the output cap.
        reference = None
        if greedy_aligned:
            reference, _ = generate(target, None, prompt, eos, new_tokens + max_draft, 0)
        completion = []
        for position in range(new_tokens):
            proposals = session.propose(policy, max_draft, record_confidence=record_confidence,
                                        record_hidden=record_draft_hidden)
            if reference is None:
                result = session.verify(proposals.tokens)
                length = result.accepted
                next_token = result.ids[0]
                pending = result.tokens[:, :1]
            else:
                draft_ids = proposals.tokens[0].tolist()
                expected = reference[position:position + max_draft]
                length = next((i for i, (a, b) in enumerate(zip(draft_ids, expected)) if a != b),
                              len(expected))
                next_token = reference[position]
                pending = session.prefix.new_tensor([[next_token]])
            hidden.append(proposals.hidden.float().cpu())
            confidence.append(confidence_features(proposals.logits).cpu())
            accepted.append(length)
            if record_confidence:
                draft_confidence.append(proposals.confidence.cpu())
            if record_draft_hidden:
                draft_hidden.append(proposals.hidden_history.cpu())

            # Advancing one token covers the same set of prefixes for every policy.
            session.commit(pending)
            completion.append(next_token)
            if completion[-1] == eos:
                break
        completions.append(completion)
    trace = {
        "hidden": torch.stack(hidden),
        "confidence": torch.stack(confidence),
        "accepted": torch.tensor(accepted, dtype=torch.long),
        "completions": completions,
        "budget": new_tokens,
    }
    if record_confidence:
        trace["draft_confidence"] = torch.stack(draft_confidence)
    if record_draft_hidden:
        trace["draft_hidden"] = torch.stack(draft_hidden)
    return trace


def load_or_collect(path, key, target, draft, prompts, eos, new_tokens, max_draft, *, record_confidence=False,
                    greedy_aligned=False):
    config = {"trace_format": 2, "models": key, "prompts": prompts, "eos": eos,
              "new_tokens": new_tokens, "max_draft": max_draft}
    if record_confidence:
        config["record_confidence"] = True
    if greedy_aligned:
        config["greedy_aligned"] = True
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["fingerprint"] == fingerprint:
            print(f"Reusing cached {path.stem} traces", flush=True)
            return saved["trace"]
    trace = collect_trace(target, draft, prompts, eos, new_tokens, max_draft, record_confidence=record_confidence,
                          greedy_aligned=greedy_aligned)
    atomic_write(path, lambda tmp: torch.save({"fingerprint": fingerprint, "trace": trace}, tmp))
    return trace


def replay(trace, costs, choose, update=None):
    """Evaluate a policy on the exact greedy positions its own rounds visit."""
    accepted = trace["accepted"].tolist()
    offset = emitted = rounds = 0
    elapsed = 0.0
    length_counts = defaultdict(Counter)
    for completion in trace["completions"]:
        remaining = len(completion)
        position = 0
        state = None
        while position < remaining:
            # The actual decoder knows its token budget, but cannot foresee EOS.
            cap = min(len(costs) - 1, trace["budget"] - position - 1)
            proposed = choose(offset + position, cap, state) if cap else 0
            if cap:
                length_counts[cap][proposed] += 1
            matches = min(proposed, accepted[offset + position])
            progress = min(matches + 1, remaining - position)
            emitted += progress
            position += progress
            rounds += 1
            elapsed += costs[proposed]
            if update is not None and proposed:
                state = update(state, min(matches, progress))
        offset += remaining
    return {
        "estimated_tokens_per_second": emitted / elapsed,
        "target_calls": rounds,
        "length_counts_by_cap": {cap: dict(counts) for cap, counts in length_counts.items()},
    }



def fit_first_confidence_lengths(trace, costs, fixed, bins=8):
    """Tune a lookup table over validation confidence quantiles by sequence replay."""
    probabilities = trace["draft_confidence"][:, 0]
    quantiles = torch.arange(1, bins) / bins
    boundaries = sorted(set(torch.quantile(probabilities, quantiles).tolist()))
    buckets = [bisect_right(boundaries, probability) for probability in probabilities.tolist()]
    lengths = [fixed] * (len(boundaries) + 1)

    def throughput():
        return replay(trace, costs, lambda row, cap, _: min(lengths[buckets[row]], cap))[
            "estimated_tokens_per_second"
        ]

    score = throughput()
    while True:
        previous = score
        for bucket in range(len(lengths)):
            best_length = lengths[bucket]
            for candidate in range(1, len(costs)):
                lengths[bucket] = candidate
                result = throughput()
                if result > score:
                    score, best_length = result, candidate
            lengths[bucket] = best_length
        if score == previous:
            return boundaries, lengths, score


def replay_confidence_threshold(trace, costs, threshold, *, online):
    confidence = trace["draft_confidence"]
    if not online:
        confidence = confidence[:, :1].expand_as(confidence)
    positions = torch.arange(1, confidence.shape[1] + 1)
    lengths = torch.where(confidence < threshold, positions, confidence.shape[1]).amin(dim=-1).tolist()
    return replay(trace, costs, lambda row, cap, state: min(lengths[row], cap))["estimated_tokens_per_second"]


def fit_confidence_threshold(trace, costs, *, online):
    scores = {i / 20: replay_confidence_threshold(trace, costs, i / 20, online=online) for i in range(21)}
    return max(scores, key=scores.get), scores


def oracle_throughput(trace, costs):
    """Upper bound for the saved continuations with perfect knowledge of all matches."""
    elapsed = 0.0
    offset = 0
    accepted = trace["accepted"].tolist()
    for completion in trace["completions"]:
        size = len(completion)
        remaining_cost = [0.0] * (size + 1)
        for position in range(size - 1, -1, -1):
            cap = min(len(costs) - 1, trace["budget"] - position - 1)
            matches = accepted[offset + position]
            remaining_cost[position] = min(
                costs[k] + remaining_cost[min(position + 1 + min(k, matches), size)]
                for k in (range(1, cap + 1) if cap else (0,))
            )
        elapsed += remaining_cost[0]
        offset += size
    return offset / elapsed


def iid_diagnostics(trace, max_draft):
    accepted = trace["accepted"]
    matches = (accepted[:, None] >= torch.arange(1, max_draft + 1)).sum(dim=0)
    at_risk = torch.cat((torch.tensor([len(accepted)]), matches[:-1]))
    pooled = matches.sum().item() / at_risk.sum().item()
    return {
        "pooled_acceptance": pooled,
        "empirical_survival": (matches / len(accepted)).tolist(),
        "iid_survival": [pooled ** step for step in range(1, max_draft + 1)],
        "conditional_acceptance": [
            numerator / denominator if denominator else None
            for numerator, denominator in zip(matches.tolist(), at_risk.tolist())
        ],
    }


@torch.no_grad()
def survival_metrics(survival, accepted):
    truth = accepted[:, None] >= torch.arange(1, survival.shape[1] + 1)
    expected = survival.sum(dim=1)
    return {
        "survival_brier": (survival - truth.float()).square().mean().item(),
        "expected_length_mae": (expected - accepted).abs().mean().item(),
        "mean_actual_accepted_length": accepted.float().mean().item(),
        "mean_predicted_accepted_length": expected.mean().item(),
    }


@torch.no_grad()
def prediction_metrics(network, features, accepted, costs):
    from .policies import best_length, hazard_loss

    survival = network.survival(features)
    expected = survival.sum(dim=1)
    chosen = best_length(survival, costs, survival.shape[1])
    by_prediction = []
    for bucket in expected.argsort().tensor_split(4):
        if bucket.numel():
            by_prediction.append({
                "prefixes": bucket.numel(),
                "mean_prediction": expected[bucket].mean().item(),
                "mean_observed": accepted[bucket].float().mean().item(),
            })
    return {
        **survival_metrics(survival, accepted),
        "hazard_nll": hazard_loss(network(features), accepted).item(),
        "by_predicted_length_quartile": by_prediction,
        "mean_recommended_draft_length": chosen.float().mean().item(),
        "recommended_length_mae_vs_actual": (chosen - accepted).abs().float().mean().item(),
        "recommended_length_exact_match": (chosen == accepted).float().mean().item(),
    }
