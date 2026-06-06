"""
Loss functions designed for long-tail / class-imbalanced distributions.
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedCELoss(nn.Module):
    """
    Cross-entropy with logit adjustment (Menon et al., 2021).

    Subtracts ``tau * log(prior)`` from logits before computing the loss,
    pushing the decision boundary toward minority classes.

    Args:
        class_counts: Number of training samples per class.
        tau: Adjustment strength (default 1.0).
    """

    def __init__(self, class_counts: List[int], tau: float = 1.0) -> None:
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32)
        prior  = counts / counts.sum()
        self.register_buffer('log_prior', torch.log(prior + 1e-12))
        self.tau = tau

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        adjusted = logits + self.tau * self.log_prior.unsqueeze(0)
        return F.cross_entropy(adjusted, target)


class BalancedSoftmaxLoss(nn.Module):
    """
    Balanced softmax loss (Ren et al., 2020).

    Adds ``log(class_count)`` to each class logit before the softmax,
    compensating for sampling bias without requiring re-sampling.

    Args:
        class_counts: Number of training samples per class.
    """

    def __init__(self, class_counts: List[int]) -> None:
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32)
        self.register_buffer('log_counts', torch.log(counts + 1e-12))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        balanced = logits + self.log_counts.unsqueeze(0)
        return F.cross_entropy(balanced, target)
