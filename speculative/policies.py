"""Fixed, moving-average, randomized, and learned proposal lengths."""

from bisect import bisect_right
from math import isfinite, log
import random
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .decoding import Policy, top_probability


class FixedPolicy(Policy):
    def __init__(self, length: int):
        self.length = length

    def choose(self, hidden: Tensor, logits: Tensor, cap: int) -> int:
        return min(self.length, cap)


class ConfidenceThresholdPolicy(Policy):
    def __init__(self, threshold: float, *, online: bool, score: str = "last_token"):
        if score not in ("last_token", "product", "geometric_mean"):
            raise ValueError(f"Unknown confidence score: {score}")
        if score != "last_token" and (not online or not 0 < threshold <= 1):
            raise ValueError("Accumulated scores require online stopping and a cutoff in (0, 1].")
        self.threshold = threshold
        self.online = online
        self.score = score
        self.log_threshold = log(threshold) if score != "last_token" else None
        self.log_sum = 0.0
        self.seen = 0

    def choose(self, hidden: Tensor, logits: Tensor, cap: int) -> int:
        if self.online:
            self.log_sum = 0.0
            self.seen = 0
            return cap
        if cap == 1:
            return cap
        return 1 if self.should_stop(logits) else cap

    def should_stop(self, logits: Tensor, *, hidden: Optional[Tensor] = None) -> bool:
        confidence = top_probability(logits)
        if self.score == "last_token":
            return bool(confidence < self.threshold)
        self.log_sum += log(confidence.item())
        self.seen += 1
        depth = self.seen if self.score == "geometric_mean" else 1
        return self.log_sum < depth * self.log_threshold


class FirstConfidenceLengthPolicy(Policy):
    """Choose any draft length using only the first guess's confidence."""

    def __init__(self, boundaries: list[float], lengths: list[int]):
        self.boundaries = boundaries
        self.lengths = lengths

    def choose(self, hidden: Tensor, logits: Tensor, cap: int) -> int:
        if cap <= 1:
            return cap
        bucket = bisect_right(self.boundaries, top_probability(logits).item())
        return min(cap, self.lengths[bucket])


class MovingAveragePolicy(Policy):
    def __init__(self, alpha: float, initial_length: float):
        self.alpha = alpha
        self.average = initial_length

    def choose(self, hidden: Tensor, logits: Tensor, cap: int) -> int:
        return min(cap, max(1, int(self.average + 0.5)))

    def observe(self, accepted: int) -> None:
        self.average += self.alpha * (accepted - self.average)


class MatchedRandomPolicy(Policy):
    def __init__(self, counts_by_cap: dict[int, dict[int, int]], rng: random.Random):
        self.distributions = {
            cap: (list(counts), list(counts.values())) for cap, counts in counts_by_cap.items()
        }
        self.full_cap = max(self.distributions)
        self.rng = rng

    def choose(self, hidden: Tensor, logits: Tensor, cap: int) -> int:
        lengths, weights = self.distributions.get(cap, self.distributions[self.full_cap])
        return min(cap, self.rng.choices(lengths, weights=weights)[0])


def confidence_features(logits: Tensor) -> Tensor:
    """Summarize the confidence distribution without recording token identities."""
    log_probs = logits.float().log_softmax(dim=-1)
    vocab_size = logits.shape[-1]
    top_probs = log_probs.topk(min(8, vocab_size), dim=-1).values.exp()
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1, keepdim=True) / log(vocab_size)
    return torch.cat((top_probs, entropy), dim=-1)


class LengthNetwork(nn.Module):
    def __init__(self, features: int, width: int, max_draft: int, dropout: float = 0.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.layers = nn.Sequential(
            nn.Linear(features, width),
            nn.Sequential(nn.GELU(), nn.Dropout(dropout)),
            nn.Linear(width, max_draft),
        )

    def forward(self, features: Tensor) -> Tensor:
        normalized = (features.float() - self.mean) / self.scale
        return self.layers(normalized.to(self.layers[0].weight.dtype)).float()

    def survival(self, features: Tensor) -> Tensor:
        # Each output is conditional on all earlier draft tokens matching.
        return self(features).sigmoid().cumprod(dim=-1)


def hazard_loss(logits: Tensor, accepted: Tensor) -> Tensor:
    positions = torch.arange(logits.shape[-1], device=logits.device)
    at_risk = accepted[:, None] >= positions
    matched = accepted[:, None] > positions
    loss = F.binary_cross_entropy_with_logits(logits, matched.float(), reduction="none")
    return (loss * at_risk).sum() / at_risk.sum()


def train_network(
    train_x: Tensor,
    train_y: Tensor,
    validation_x: Tensor,
    validation_y: Tensor,
    *,
    max_draft: int,
    width: int,
    epochs: int,
    seed: int,
    device: Optional[torch.device] = None,
    dropout: float = 0.0,
    log_progress: bool = False,
) -> tuple[LengthNetwork, list[dict]]:
    # Restore the best validation epoch before computing the held-out diagnostics.
    torch.manual_seed(seed)
    network = LengthNetwork(train_x.shape[1], width, max_draft, dropout=dropout)
    if device is not None:
        # Keep parameters, gradients, and the AdamW moments in FP32 during training.
        network.to(device=device, dtype=torch.float32)
        train_x, train_y = train_x.to(device), train_y.to(device)
        validation_x, validation_y = validation_x.to(device), validation_y.to(device)
    network.mean.copy_(train_x.mean(dim=0))
    network.scale.copy_(train_x.std(dim=0, unbiased=False).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(network.parameters(), lr=2e-3,
                                 fused=True if device is not None and device.type == "cuda" else None)
    history = []
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        network.train()
        for batch in torch.randperm(len(train_x)).split(128):
            loss = hazard_loss(network(train_x[batch]), train_y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            train_loss = hazard_loss(network(train_x), train_y).item()
            validation_loss = hazard_loss(network(validation_x), validation_y).item()
        history.append({"epoch": epoch, "train_nll": train_loss, "validation_nll": validation_loss})
        if log_progress:
            print(f"Epoch {epoch:2d}/{epochs}: train NLL {train_loss:.6f}, validation NLL {validation_loss:.6f}",
                  flush=True)
        if not isfinite(train_loss) or not isfinite(validation_loss):
            raise RuntimeError(f"Nonfinite controller loss at epoch {epoch}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_weights = {key: value.clone() for key, value in network.state_dict().items()}
    network.load_state_dict(best_weights)
    return network.cpu(), history


class NeuralPolicy(Policy):
    def __init__(
        self,
        network: LengthNetwork,
        costs: Tensor,
        use_confidence: bool = False,
        overlap: bool = False,
    ):
        self.network = network
        self.costs = costs
        self.use_confidence = use_confidence
        self.stream = torch.cuda.Stream(device=costs.device) if overlap else None

    def _survival(self, hidden: Tensor, logits: Tensor) -> Tensor:
        features = confidence_features(logits) if self.use_confidence else hidden
        return self.network.survival(features)

    def _decision(self, hidden: Tensor, logits: Tensor, cap: int) -> Tensor:
        return best_length(self._survival(hidden, logits), self.costs, cap)

    def choose(self, hidden: Tensor, logits: Tensor, cap: int) -> int:
        if cap == 1:
            return 1
        return int(self._decision(hidden, logits, cap).item())

    def schedule(self, hidden: Tensor, logits: Tensor, cap: int) -> Tensor:
        self.stream.wait_stream(torch.cuda.current_stream(self.costs.device))
        with torch.cuda.stream(self.stream):
            decision = self._decision(hidden, logits, cap)
            if self.use_confidence:
                logits.record_stream(self.stream)
            else:
                hidden.record_stream(self.stream)
        return decision


class OnlineNeuralPolicy(NeuralPolicy):
    """Refresh the predicted remaining agreement length at each provisional prefix."""

    online = True

    def __init__(self, network: LengthNetwork, costs: Tensor, *, use_confidence: bool = False):
        super().__init__(network, costs, use_confidence)

    def choose(self, hidden: Tensor, logits: Tensor, cap: int) -> int:
        self.cap = cap
        self.depth = 0
        self.prefix_survival = 1.0
        self.expected_prefix_matches = 0.0
        return cap

    def should_stop(self, logits: Tensor, *, hidden: Tensor) -> bool:
        self.depth += 1
        # The current input conditions on the previous guesses. Carry forward
        # their estimated joint survival before forecasting the remaining suffix.
        remaining = self.cap - self.depth + 1
        survival = self.prefix_survival * self._survival(hidden, logits)[:remaining]
        expected = 1.0 + self.expected_prefix_matches + survival.cumsum(dim=0)
        best_additional = (expected / self.costs[self.depth:self.cap + 1]).argmax()
        self.prefix_survival = survival[0]
        self.expected_prefix_matches = self.expected_prefix_matches + self.prefix_survival
        return int(best_additional.item()) == 0


def best_length(survival: Tensor, costs: Tensor, cap: int) -> Tensor:
    # E[emitted | k] = 1 + sum_{j=1}^k P(A >= j) away from EOS.
    expected = 1.0 + survival[..., :cap].cumsum(dim=-1)
    return (expected / costs[1:cap + 1]).argmax(dim=-1) + 1
