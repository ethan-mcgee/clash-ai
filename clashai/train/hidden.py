"""A correction to PPO's critic from what the learner can't see: the opponent's hand, next card and
elixir, read from the opponent's own view, in training only (AlphaStar gave its value function
the opponent's information; the policy never sees it).

The critic's own value is trained as before. The correction is a small network of its own, added
to the critic's value before the tanh and trained on the critic's features detached, so the plain
critic is untouched by it and both can be compared. Its last layer starts at zero: at first the
corrected value is the plain one.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

HIDDEN_INTS = 6
"""Per decision: the opponent's four hand cards, its next card, its elixir."""


def hidden_ints(header: np.ndarray, spec) -> np.ndarray:
    """The opponent's hidden information ``(B, 6)`` from its own observations' headers."""
    cols = list(spec.header["hand_card"][:spec.hand_slots]) + [spec.header["next_card"][0],
                                                                spec.header["elixir"][0]]
    return header[:, cols].astype(np.int32)


class HiddenCorrection(nn.Module):
    def __init__(self, vocab: int, d_match: int, width: int = 128, embed: int = 32):
        super().__init__()
        self.vocab = vocab
        self.hand = nn.Embedding(vocab + 1, embed)  # the last row for a card not known
        self.next = nn.Embedding(vocab + 1, embed)
        self.mlp = nn.Sequential(nn.Linear(d_match + 2 * embed + 1, width), nn.GELU(),
                                 nn.Linear(width, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, match: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """The correction to the value's logit per row; ``match`` is the critic's match vector,
        ``hidden`` the ints of :func:`hidden_ints`."""
        hidden = hidden.long()
        cards = hidden[:, :5]
        cards = torch.where((cards >= 0) & (cards < self.vocab), cards,
                            torch.full_like(cards, self.vocab))
        x = torch.cat([match.detach().float(), self.hand(cards[:, :4]).sum(1),
                       self.next(cards[:, 4]), hidden[:, 5:6].float() / 100_000], -1)
        return self.mlp(x).squeeze(-1)


def corrected_value(critic_net, out: dict, correction: HiddenCorrection,
                    hidden: torch.Tensor) -> torch.Tensor:
    """The corrected value, -1 to 1: the critic's value logit (detached) plus the correction."""
    logit = critic_net.value_head(out["match"].detach()).squeeze(-1).float().detach()
    return torch.tanh(logit + correction(out["match"], hidden))
