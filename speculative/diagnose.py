"""Compare the target's logits at the first FP16 greedy disagreement."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .decoding import DecodeSession, generate
from .policies import FixedPolicy
from .sources import load_pythia_experiment
from .traces import atomic_write

AFFECTED = (0, 2, 6, 7, 8, 9, 11, 12, 21, 25, 26, 29, 33, 36, 41, 47)


def single_token_cache(target, prompt, continuation):
    session = DecodeSession(target, None, prompt, None)
    pending = session.prefix[:, -1:]
    for token in continuation:
        target.forward(pending, session.target_cache, 1)
        pending = pending.new_tensor([[token]])
    return session.target_cache, pending


def top_tokens(logits):
    logits = logits.float()
    values, ids = logits.topk(2)
    return {
        "argmax": logits.argmax().item(),
        "top_ids": ids.tolist(),
        "top_logits": values.tolist(),
        "margin": (values[0] - values[1]).item(),
    }


def locate_disagreement(target, draft, prompt, eos, reference, length):
    speculative = DecodeSession(target, draft, prompt, eos)
    policy = FixedPolicy(length)
    position = 0
    while position < len(reference):
        cap = min(length, len(reference) - position - 1)
        proposals = speculative.propose(policy, cap).tokens if cap else None
        verified = speculative.verify(proposals)
        expected = reference[position:position + len(verified.ids)]
        if verified.ids != expected:
            relative = next(i for i, (a, b) in enumerate(zip(verified.ids, expected)) if a != b)
            offset = position + relative
            pending = speculative.prefix[:, -1:]
            block = pending if proposals is None else torch.cat((pending, proposals), dim=1)
            speculative.target_cache.crop(len(prompt) + position - 1)
            reused, _ = target.forward(block, speculative.target_cache, block.shape[1])
            rebuilt, _ = single_token_cache(target, prompt, reference[:position])
            rebuilt_logits, _ = target.forward(block, rebuilt, block.shape[1])
            scalar, pending = single_token_cache(target, prompt, reference[:offset])
            scalar_logits, _ = target.forward(pending, scalar, 1)
            ground_truth = torch.tensor(reference[position:offset], device=block.device)
            assert torch.equal(block[0, 1:relative + 1], ground_truth)
            scalar_row = scalar_logits[0, 0].float()
            rebuilt_row = rebuilt_logits[0, relative].float()
            reused_row = reused[0, relative].float()
            return {
                "token_offset": offset,
                "round_start": position,
                "target_input_width": block.shape[1],
                "verified_token": verified.ids[relative],
                "reference_token": reference[offset],
                "reused_block": top_tokens(reused_row),
                "rebuilt_block": top_tokens(rebuilt_row),
                "scalar": top_tokens(scalar_row),
                "max_logit_difference_block_vs_scalar": (rebuilt_row - scalar_row).abs().max().item(),
                "max_logit_difference_reused_vs_rebuilt": (reused_row - rebuilt_row).abs().max().item(),
            }
        speculative.commit(verified.tokens)
        position += len(verified.ids)
        if verified.ids[-1] == eos:
            break
    return None


def finite_scalar_logits(target, prompt, reference):
    session = DecodeSession(target, None, prompt, None)
    pending = session.prefix[:, -1:]
    finite = []
    for token in reference:
        logits, _ = target.forward(pending, session.target_cache, 1)
        finite.append(torch.isfinite(logits).all())
        pending = pending.new_tensor([[token]])
    return bool(torch.stack(finite).all())


ATTENTION = {
    "sdpa": ("sdpa", None),
    "eager": ("eager", None),
    "sdpa_math": ("sdpa", SDPBackend.MATH),
    "eager_fp32_scores": ("eager_fp32_scores", None),
    "flash_attention_v1": ("flash_attention_v1", None),
}


@torch.inference_mode()
def run(device, output, candidates=tuple(ATTENTION)[:-1]):
    device = torch.device(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    results = {}
    defaults = {}
    for name in candidates:
        attention, backend = ATTENTION[name]
        draft, target, prompts, eos = load_pythia_experiment(
            device, torch.float16, attention, {"train": 1, "validation": 1, "test": 48}, 48, 42, 32, 8,
        )
        checks = []
        with sdpa_kernel(backend) if backend is not None else nullcontext():
            for excerpt in (12, *[i for i in AFFECTED if i != 12], 1, 3):
                prompt = prompts["test"][excerpt]
                reference = generate(target, None, prompt, eos, 32, 0)[0]
                if name == "sdpa":
                    defaults[excerpt] = reference
                detail = locate_disagreement(target, draft, prompt, eos, reference, length=2)
                checks.append({"excerpt": excerpt, "finite_scalar_logits": finite_scalar_logits(target, prompt, reference), "matches_default_greedy": reference == defaults[excerpt],
                               "disagreement": detail})
                if excerpt == 12:
                    print(f"{name}, excerpt 12: {detail}", flush=True)
        agreements = sum(row["disagreement"] is None for row in checks)
        finite = sum(row["finite_scalar_logits"] for row in checks)
        print(f"{name}: {agreements}/{len(checks)} exact fixed-length completions, {finite}/{len(checks)} finite scalar outputs", flush=True)
        results[name] = {"agreements": agreements, "finite_scalar_outputs": finite, "excerpts": checks}
        atomic_write(output, lambda path: path.write_text(json.dumps(results, indent=2) + "\n"))
        del target, draft
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flash-v1", action="store_true",
                        help="Compare FlashAttention v1 with the original SDPA setup.")
    args = parser.parse_args()
    if args.flash_v1:
        run(args.device, args.output, ("sdpa", "flash_attention_v1"))
    else:
        run(args.device, args.output)


if __name__ == "__main__":
    main()
