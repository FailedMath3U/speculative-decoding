"""Calibrate verifier costs and time fully decoded, token-checked completions."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import random
from statistics import median
from time import perf_counter

import torch

from .decoding import DecodeSession, generate
from .policies import FixedPolicy


@dataclass
class Benchmark:
    target: object
    draft: object
    device: torch.device
    eos: int
    new_tokens: int
    max_draft: int

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    @torch.inference_mode()
    def calibrate(self, prompts: list[list[int]]) -> list[dict]:
        # Warm both code paths. Measure per-round costs separately from prefill.
        generate(self.target, None, prompts[0], self.eos, self.new_tokens, 0)
        generate(self.target, self.draft, prompts[0], self.eos,
                 self.new_tokens, self.max_draft, FixedPolicy(self.max_draft))
        samples = [[] for _ in range(self.max_draft + 1)]
        for index, prompt in enumerate(prompts):
            for offset in range(len(samples)):
                length = (offset + index) % len(samples)
                policy = FixedPolicy(length) if length else None
                session = DecodeSession(self.target, self.draft if length else None, prompt, self.eos)
                remaining = self.new_tokens
                while remaining > length:
                    self.synchronize()
                    start = perf_counter()
                    result = session.step(policy, length)
                    self.synchronize()
                    samples[length].append(perf_counter() - start)
                    remaining -= len(result.ids)
                    if result.ids[-1] == self.eos:
                        break
        return [{"draft_length": k, "median_seconds": median(times), "rounds": len(times)}
                for k, times in enumerate(samples)]

    @torch.inference_mode()
    def greedy_references(self, prompts):
        return [generate(self.target, None, prompt, self.eos, self.new_tokens, 0)[0]
                for prompt in prompts]

    @torch.inference_mode()
    def run(self, prompts, expected, warmup_prompt, methods, repeats, seed, *, record_mismatches=False):
        rows = []
        histograms = defaultdict(Counter)
        for method, build in methods.items():
            policy = build(random.Random(seed))
            generate(self.target, self.draft if policy else None, warmup_prompt,
                     self.eos, self.new_tokens, self.max_draft if policy else 0, policy)

        order = list(methods)
        random.Random(seed).shuffle(order)
        for repeat in range(repeats):
            print(f"Benchmark {repeat + 1}/{repeats} · {len(prompts)} excerpts × {len(order)} policies", flush=True)
            prompt_ids = list(range(len(prompts)))
            random.Random(seed + repeat).shuffle(prompt_ids)
            generators = {method: random.Random(seed + repeat) for method in methods}
            for index, prompt_id in enumerate(prompt_ids):
                prompt = prompts[prompt_id]
                offset = (index + repeat) % len(order)
                for method in order[offset:] + order[:offset]:
                    policy = methods[method](generators[method])
                    self.synchronize()
                    start = perf_counter()
                    ids, rounds = generate(
                        self.target, self.draft if policy else None, prompt, self.eos,
                        self.new_tokens, self.max_draft if policy else 0, policy,
                    )
                    self.synchronize()
                    elapsed = perf_counter() - start
                    mismatch = None
                    if ids != expected[prompt_id]:
                        mismatch = next(
                            (i for i, pair in enumerate(zip(ids, expected[prompt_id])) if pair[0] != pair[1]),
                            min(len(ids), len(expected[prompt_id])),
                        )
                        if not record_mismatches:
                            raise RuntimeError(
                                f"{method} disagreed with the greedy reference on test prompt {prompt_id} "
                                f"at generated token {mismatch}. Try --attention eager --dtype float32."
                            )
                    proposed = sum(step.proposed for step in rounds)
                    accepted = sum(step.accepted for step in rounds)
                    histograms[method].update(step.proposed for step in rounds if step.proposed)
                    rows.append({
                        "repeat": repeat + 1, "method": method, "prompt_id": prompt_id,
                        "seconds": elapsed, "generated_tokens": len(ids), "target_decode_calls": len(rounds),
                        "draft_tokens": proposed, "accepted_draft_tokens": accepted,
                        "greedy_match": mismatch is None, "first_greedy_mismatch": mismatch,
                    })
                if (index + 1) % 12 == 0:
                    print(f"Benchmark {repeat + 1}/{repeats} · {index + 1}/{len(prompts)} excerpts done", flush=True)
        return rows, {method: dict(counts) for method, counts in histograms.items()}


def summarize(rows, histograms, methods, repeats):
    summary = {}
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        throughputs = []
        for repeat in range(1, repeats + 1):
            batch = [row for row in subset if row["repeat"] == repeat]
            throughputs.append(sum(row["generated_tokens"] for row in batch) / sum(row["seconds"] for row in batch))
        tokens = sum(row["generated_tokens"] for row in subset)
        proposed = sum(row["draft_tokens"] for row in subset)
        accepted = sum(row["accepted_draft_tokens"] for row in subset)
        calls = sum(row["target_decode_calls"] for row in subset)
        summary[method] = {
            "tokens_per_second": median(throughputs),
            "tokens_per_second_by_repeat": throughputs,
            "mean_prompt_ms": 1000 * sum(row["seconds"] for row in subset) / len(subset),
            "target_calls_per_100_tokens": 100 * calls / tokens,
            "draft_acceptance_rate": accepted / proposed if proposed else None,
            "mean_proposal_length": proposed / sum(histograms[method].values()) if proposed else None,
            "proposal_length_counts": histograms.get(method, {}),
            "greedy_matches": sum(row["greedy_match"] for row in subset),
            "completions": len(subset),
        }
    for metrics in summary.values():
        metrics["speedup_vs_fixed"] = metrics["tokens_per_second"] / summary["fixed"]["tokens_per_second"]
        metrics["speedup_vs_target"] = metrics["tokens_per_second"] / summary["target_greedy"]["tokens_per_second"]
    return summary
