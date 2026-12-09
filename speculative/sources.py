"""Model and prompt sources for the Pythia experiment and the offline smoke run."""

from concurrent.futures import ThreadPoolExecutor
import random
from typing import Optional

import torch
from torch import Tensor

DRAFT_ID = "EleutherAI/pythia-70m"
DRAFT_REVISION = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
TARGET_ID = "EleutherAI/pythia-410m"
TARGET_REVISION = "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SPLITS = ("train", "validation", "test")


class PythiaModel:
    def __init__(self, model):
        self.model = model
        self.device = model.device

    def new_cache(self):
        from transformers import DynamicCache

        return DynamicCache()

    def forward(self, tokens: Tensor, cache, logits_to_keep: int) -> tuple[Optional[Tensor], Tensor]:
        output = self.model.gpt_neox(input_ids=tokens, past_key_values=cache, use_cache=True)
        hidden = output.last_hidden_state
        logits = self.model.embed_out(hidden[:, -logits_to_keep:]) if logits_to_keep else None
        return logits, hidden


def eager_fp32_scores(module, query, key, value, attention_mask, scaling, dropout=0.0,
                      head_mask=None, **kwargs):
    """Keep the score matmul in FP32 so its unscaled result cannot overflow FP16."""
    scores = (query.float() @ key.float().transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask[..., :key.shape[-2]]
    weights = scores.softmax(dim=-1).to(value.dtype)
    if head_mask is not None:
        weights = weights * head_mask
    weights = torch.nn.functional.dropout(weights, p=dropout, training=module.training)
    return (weights @ value).transpose(1, 2).contiguous(), weights


def flash_attention_v1(module, query, key, value, attention_mask, scaling, dropout=0.0,
                       head_mask=None, **kwargs):
    from flash_attn.flash_attn_interface import flash_attn_unpadded_func

    batch, heads, queries, width = query.shape
    keys = key.shape[-2]
    if batch != 1 or head_mask is not None:
        raise ValueError("FlashAttention v1 mode expects one unpadded sequence with all heads enabled.")

    query, key, value = (state[0].transpose(0, 1).contiguous() for state in (query, key, value))
    # V1 aligns the causal mask at the first query. Align cached block queries
    # with their key positions by prepending dummy queries and dropping their output.
    padding = keys - queries if queries > 1 else 0
    if padding:
        query = torch.cat((query.new_zeros((padding, heads, width)), query), dim=0)
    query_offsets = torch.tensor([0, query.shape[0]], dtype=torch.int32, device=query.device)
    key_offsets = torch.tensor([0, keys], dtype=torch.int32, device=query.device)
    output = flash_attn_unpadded_func(
        query, key, value, query_offsets, key_offsets, query.shape[0], keys, dropout,
        softmax_scale=scaling, causal=queries > 1,
    )
    return output[padding:].unsqueeze(0), None


def load_pythia_experiment(
    device: torch.device,
    dtype: torch.dtype,
    attention: str,
    counts: dict[str, int],
    width: int,
    seed: int,
    new_tokens: int,
    max_draft: int,
):
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import tqdm
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    custom_attention = {"eager_fp32_scores": eager_fp32_scores, "flash_attention_v1": flash_attention_v1}
    if attention in custom_attention:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        if attention == "flash_attention_v1":
            if device.type != "cuda" or dtype != torch.float16:
                raise ValueError("FlashAttention v1 mode requires CUDA and float16 weights.")
            from importlib.metadata import version

            installed = version("flash-attn")
            if not installed.startswith("1."):
                raise ValueError(f"Expected FlashAttention v1, found {installed}")
            print(f"Using official FlashAttention {installed} with FP16 model weights", flush=True)
        ALL_ATTENTION_FUNCTIONS.register(attention, custom_attention[attention])

    def snapshot(model_id, revision):
        # Each snapshot temporarily manages its progress class's lock.
        class SnapshotProgress(tqdm):
            pass

        return snapshot_download(
            model_id,
            revision=revision,
            allow_patterns=["config.json", "generation_config.json", "model.safetensors",
                            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
            tqdm_class=SnapshotProgress,
        )

    def load(path):
        model = GPTNeoXForCausalLM.from_pretrained(
            path, local_files_only=True, use_safetensors=True, torch_dtype=dtype,
            attn_implementation=attention,
        ).to(device).eval()
        actual = {p.dtype for p in model.parameters() if p.is_floating_point()}
        if actual != {dtype}:
            raise RuntimeError(f"Expected all floating-point weights to be {dtype}, found {actual}")
        print(f"Verified {model.config.hidden_size}-wide Pythia weights: {dtype} on {device}", flush=True)
        return model

    # Download independent inputs together while keeping model construction on
    # the main thread. Hugging Face caches completed files across runs.
    with ThreadPoolExecutor(max_workers=3) as pool:
        draft_snapshot = pool.submit(snapshot, DRAFT_ID, DRAFT_REVISION)
        target_snapshot = pool.submit(snapshot, TARGET_ID, TARGET_REVISION)
        dataset_load = pool.submit(load_dataset, DATASET_ID, DATASET_CONFIG, revision=DATASET_REVISION)
        draft_path = draft_snapshot.result()
        tokenizer = AutoTokenizer.from_pretrained(draft_path, local_files_only=True)
        draft = load(draft_path)
        target = load(target_snapshot.result())
        dataset = dataset_load.result()

    if draft.config.vocab_size != target.config.vocab_size:
        raise ValueError("These model revisions have different output vocabularies.")
    if draft.config.eos_token_id != target.config.eos_token_id:
        raise ValueError("These model revisions have different EOS tokens.")
    context = min(draft.config.max_position_embeddings, target.config.max_position_embeddings)
    if width + new_tokens - 1 + max_draft > context:
        raise ValueError(f"The prompt plus trace lookahead would exceed the {context}-token model context.")
    prompts = sample_wikitext_prompts(dataset, tokenizer, counts, width, seed)
    return PythiaModel(draft), PythiaModel(target), prompts, target.config.eos_token_id


def sample_wikitext_prompts(dataset, tokenizer, counts: dict[str, int], width: int, seed: int):
    prompts = {}
    seen = set()
    for index, split in enumerate(SPLITS):
        if counts[split] == 0:
            prompts[split] = []
            continue
        rows = dataset[split]
        rng = random.Random(seed + index)
        torch_rng = torch.Generator().manual_seed(seed + index)
        order = torch.randperm(len(rows), generator=torch_rng)
        selected = []
        for batch in order.split(64):
            texts = rows[batch.tolist()]["text"]
            encoded = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
            for tokens in encoded:
                if len(tokens) < width:
                    continue
                start = rng.randrange(len(tokens) - width + 1)
                prompt = tuple(tokens[start:start + width])
                if prompt not in seen:
                    seen.add(prompt)
                    selected.append(list(prompt))
                if len(selected) == counts[split]:
                    break
            if len(selected) == counts[split]:
                break
        if len(selected) != counts[split]:
            raise ValueError(f"Found {len(selected)} distinct {split} prompts of {width} tokens.")
        prompts[split] = selected
    return prompts


class ToyCache:
    def __init__(self, device: torch.device):
        self.tokens = torch.empty((1, 0), dtype=torch.long, device=device)

    def get_seq_length(self) -> int:
        return self.tokens.shape[1]

    def crop(self, length: int) -> None:
        self.tokens = self.tokens[:, :length]


class ToyModel:
    """A tiny causal model with prefix-dependent agreement and a rewindable cache."""

    def __init__(self, draft: bool, device: torch.device, eos_at: Optional[int] = None):
        self.draft = draft
        self.device = device
        self.eos_at = eos_at
        self.vocab_size = 32

    def new_cache(self):
        return ToyCache(self.device)

    def forward(self, tokens: Tensor, cache: ToyCache, logits_to_keep: int):
        cache.tokens = torch.cat((cache.tokens, tokens), dim=1)
        positions = torch.arange(1, cache.tokens.shape[1] + 1, device=self.device)
        signature = (cache.tokens * (positions * 2 + 3)).cumsum(dim=-1) + positions * 17
        signature = signature[:, -tokens.shape[1]:]
        positions = positions[-tokens.shape[1]:].unsqueeze(0)
        difficulty = (signature // 23) % 4
        match = (signature % 19) < (difficulty * 4 + 5)
        target = 1 + (signature % (self.vocab_size - 1))
        if self.eos_at is not None:
            target = target.masked_fill(positions == self.eos_at, 0)
        top = torch.where(match, target, 1 + target % (self.vocab_size - 1)) if self.draft else target
        hidden = torch.stack(
            (difficulty / 3, signature % 19 / 18, tokens / 31, (positions % 7 / 6).expand_as(tokens)),
            dim=-1,
        )
        logits = None
        if logits_to_keep:
            vocab = torch.arange(self.vocab_size, device=self.device)
            logits = -((vocab - top[:, -logits_to_keep:, None]).abs() % 17).float() / 5
            logits.scatter_(-1, top[:, -logits_to_keep:, None], 1.0 + hidden[:, -logits_to_keep:, :1])
        return logits, hidden


def smoke_prompts(counts: dict[str, int], width: int, seed: int):
    rng = random.Random(seed)
    return {split: [[rng.randrange(1, 32) for _ in range(width)] for _ in range(counts[split])]
            for split in SPLITS}
