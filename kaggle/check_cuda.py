"""Check the real model pair and cached verification path on one GPU prompt."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speculative.decoding import generate
from speculative.policies import FixedPolicy
from speculative.sources import load_pythia_experiment


@torch.inference_mode()
def main():
    device = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = torch.cuda.get_device_properties(device)
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {gpu.name}, "
          f"{gpu.total_memory / 2**30:.1f} GiB", flush=True)
    draft, target, prompts, eos = load_pythia_experiment(
        device, torch.float16, "sdpa", {"train": 1, "validation": 1, "test": 1}, 48, 42, 32, 8)
    prompt = prompts["validation"][0]
    greedy, _ = generate(target, None, prompt, eos, 32, 0)
    proposed, _ = generate(target, draft, prompt, eos, 32, 8, FixedPolicy(3))
    if proposed != greedy:
        raise ValueError("The CUDA sanity check disagreed with target-only greedy decoding")
    print(f"Sanity check matched all {len(greedy)} generated tokens. "
          f"Peak allocated GPU memory {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB.")


if __name__ == "__main__":
    main()
