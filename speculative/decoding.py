"""Cached greedy generation for a single prompt."""

from dataclasses import dataclass
from typing import Optional, Protocol

import torch
from torch import Tensor


class Cache(Protocol):
    def get_seq_length(self) -> int: ...
    def crop(self, length: int) -> None: ...


class LanguageModel(Protocol):
    device: torch.device

    def new_cache(self) -> Cache: ...

    def forward(
        self, tokens: Tensor, cache: Cache, logits_to_keep: int
    ) -> tuple[Optional[Tensor], Tensor]: ...


class Policy:
    stream: Optional[torch.cuda.Stream] = None
    online: bool = False

    def choose(self, hidden: Tensor, logits: Tensor, cap: int) -> int:
        raise NotImplementedError

    def schedule(self, hidden: Tensor, logits: Tensor, cap: int) -> Tensor:
        raise NotImplementedError

    def should_stop(self, logits: Tensor, *, hidden: Tensor) -> bool:
        raise NotImplementedError

    def observe(self, accepted: int) -> None:
        pass


def top_probability(logits: Tensor) -> Tensor:
    return logits.float().log_softmax(dim=-1).amax(dim=-1).exp()


@dataclass
class Draft:
    tokens: Tensor
    hidden: Tensor
    logits: Tensor
    confidence: Optional[Tensor] = None
    hidden_history: Optional[Tensor] = None


@dataclass
class Round:
    tokens: Tensor
    ids: list[int]
    proposed: int
    accepted: int


@dataclass
class RoundStats:
    cap: int
    proposed: int
    accepted: int


class DecodeSession:
    def __init__(
        self,
        target: LanguageModel,
        draft: Optional[LanguageModel],
        prompt: list[int],
        eos: Optional[int],
    ):
        if not prompt:
            raise ValueError("Generation requires at least one prompt token.")
        self.target = target
        self.draft = draft
        self.eos = eos
        self.prefix = torch.tensor([prompt], device=target.device, dtype=torch.long)
        self.target_cache = target.new_cache()
        self.draft_cache = draft.new_cache() if draft is not None else None
        if len(prompt) > 1:
            # The final committed token is the first input of the verification round.
            target.forward(self.prefix[:, :-1], self.target_cache, 0)
            if draft is not None:
                draft.forward(self.prefix[:, :-1], self.draft_cache, 0)

    def propose(self, policy: Policy, cap: int, *, record_confidence: bool = False,
                record_hidden: bool = False) -> Draft:
        pending = self.prefix[:, self.draft_cache.get_seq_length():]
        logits, step_hidden = self.draft.forward(pending, self.draft_cache, 1)
        first_logits = logits[0, -1]
        hidden = step_hidden[0, -1]

        logit_history = [first_logits] if record_confidence else None
        hidden_history = [hidden] if record_hidden else None
        if policy.stream is not None and cap > 1:
            # The first draft token is needed for every length. Its successor's
            # logits can be computed while the controller chooses a length.
            decision = policy.schedule(hidden, first_logits, cap)
            proposals = [first_logits.argmax().view(1, 1)]
            logits, step_hidden = self.draft.forward(proposals[-1], self.draft_cache, 1)
            torch.cuda.current_stream(self.draft.device).wait_stream(policy.stream)
            length = int(decision.item())
            if length > 1:
                proposals.append(logits.argmax(dim=-1))
                if logit_history is not None:
                    logit_history.append(logits[0, -1])
                if hidden_history is not None:
                    hidden_history.append(step_hidden[0, -1])
        else:
            length = policy.choose(hidden, first_logits, cap)
            proposals = [first_logits.argmax().view(1, 1)]

        for _ in range(len(proposals), length):
            if policy.online and policy.should_stop(logits[0, -1], hidden=step_hidden[0, -1]):
                break
            logits, step_hidden = self.draft.forward(proposals[-1], self.draft_cache, 1)
            proposals.append(logits.argmax(dim=-1))
            if logit_history is not None:
                logit_history.append(logits[0, -1])
            if hidden_history is not None:
                hidden_history.append(step_hidden[0, -1])

        confidence = top_probability(torch.stack(logit_history)) if logit_history is not None else None
        history = torch.stack(hidden_history) if hidden_history is not None else None
        return Draft(torch.cat(proposals, dim=1), hidden, first_logits, confidence, history)

    def verify(self, proposals: Optional[Tensor]) -> Round:
        pending = self.prefix[:, -1:]
        count = 0 if proposals is None else proposals.shape[1]
        target_input = pending if proposals is None else torch.cat((pending, proposals), dim=1)
        logits, _ = self.target.forward(target_input, self.target_cache, count + 1)
        verified = logits.argmax(dim=-1)
        if proposals is None:
            return Round(verified, [int(verified.item())], 0, 0)

        # One host transfer per verification round. Logit j is the target's
        # prediction after consuming the pending token and j proposed tokens.
        ids = torch.cat((verified, proposals), dim=1)[0].tolist()
        target_ids, draft_ids = ids[:count + 1], ids[count + 1:]
        accepted = next((i for i in range(count) if draft_ids[i] != target_ids[i]), count)
        emitted = target_ids[:accepted + 1]
        if self.eos in emitted:
            emitted = emitted[:emitted.index(self.eos) + 1]
        return Round(verified[:, :len(emitted)], emitted, count, min(accepted, len(emitted)))

    def commit(self, tokens: Tensor) -> None:
        self.prefix = torch.cat((self.prefix, tokens), dim=1)
        rollback_to = self.prefix.shape[1] - 1
        self.target_cache.crop(rollback_to)
        if self.draft_cache is not None:
            self.draft_cache.crop(rollback_to)

    def step(self, policy: Optional[Policy], cap: int) -> Round:
        proposals = None if policy is None or cap == 0 else self.propose(policy, cap).tokens
        result = self.verify(proposals)
        self.commit(result.tokens)
        if result.proposed:
            policy.observe(result.accepted)
        return result


def generate(
    target: LanguageModel,
    draft: Optional[LanguageModel],
    prompt: list[int],
    eos: Optional[int],
    new_tokens: int,
    max_draft: int,
    policy: Optional[Policy] = None,
) -> tuple[list[int], list[RoundStats]]:
    session = DecodeSession(target, draft, prompt, eos)
    tokens: list[int] = []
    rounds = []
    while len(tokens) < new_tokens:
        cap = min(max_draft, new_tokens - len(tokens) - 1)
        result = session.step(policy, cap)
        tokens.extend(result.ids)
        rounds.append(RoundStats(cap, result.proposed, result.accepted))
        if tokens[-1] == eos:
            break
    return tokens, rounds
