"""Project concatenated event features into transformer tokens."""

import torch
from torch import nn

try:
    from .ModelConfig import ModelConfig
except ImportError:
    from ModelConfig import ModelConfig


class EventEncoderMLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        """
        Configure the shared event token projection.

        config : Transformer model configuration.
        """
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(config.event_feature_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )

    def forward(self, events: torch.Tensor) -> torch.Tensor:
        """
        Project event feature vectors into transformer token vectors.

        events : Event feature batch.

        return : Transformer token batch.
        """
        if events.dim() != 3:
            raise ValueError("events must have shape [batch, events, features]")
        return self.projection(events)
