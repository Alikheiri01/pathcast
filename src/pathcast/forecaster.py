"""Trajectory forecasters: a constant velocity baseline and a small Transformer.

Both take observed positions (batch, 8, 2) in metres and return (batch, 12, 2).
"""

import torch
from torch import nn

from pathcast.data import OBSERVED, PREDICTED


def constant_velocity(observed: torch.Tensor) -> torch.Tensor:
    """Assume the person keeps their last step. The model has to beat this."""
    last = observed[:, -1:]
    velocity = last - observed[:, -2:-1]
    steps = torch.arange(1, PREDICTED + 1, device=observed.device).view(1, -1, 1)
    return last + velocity * steps


class Forecaster(nn.Module):
    """Predicts how each future step differs from constant velocity.

    Converting positions to steps happens inside the model, so it is part of the
    ONNX file later and the service cannot forget it.
    """

    def __init__(self, width: int = 64, layers: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.embed = nn.Linear(2, width)
        self.position = nn.Parameter(torch.randn(1, OBSERVED - 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, 0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear((OBSERVED - 1) * width, PREDICTED * 2)
        # Zero output at the start means training begins at the baseline.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, observed: torch.Tensor) -> torch.Tensor:
        steps = observed[:, 1:] - observed[:, :-1]
        encoded = self.encoder(self.embed(steps) + self.position)
        correction = self.head(encoded.flatten(1)).view(-1, PREDICTED, 2)
        # Scaled down: corrections add up over 12 steps, so large early updates diverge.
        future_steps = steps[:, -1:] + 0.1 * correction
        return observed[:, -1:] + future_steps.cumsum(dim=1)


def displacement_errors(predicted: torch.Tensor, actual: torch.Tensor) -> tuple[float, float]:
    """ADE: mean distance over all steps. FDE: mean distance at the last step."""
    distance = torch.linalg.norm(predicted - actual, dim=-1)
    return distance.mean().item(), distance[:, -1].mean().item()
