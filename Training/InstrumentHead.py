"""Instrument-specific fixed-slot prediction head."""

import torch
from torch import nn

try:
    from .ModelConfig import ModelConfig
except ImportError:
    from ModelConfig import ModelConfig


class InstrumentHead(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        """
        Configure one accompaniment instrument prediction head.

        config : Transformer model configuration.
        """
        super().__init__()
        self.output_events = config.output_events
        self.slot_embeddings = nn.Parameter(
            torch.zeros(config.output_events, config.hidden_size)
        )
        nn.init.normal_(self.slot_embeddings, std=0.02)
        self.slot_mlp = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        self.event_type = nn.Linear(config.hidden_size, config.event_type_classes)
        self.pitch = nn.Linear(config.hidden_size, config.pitch_classes)
        self.relative_time = nn.Linear(config.hidden_size, 1)
        self.velocity = nn.Linear(config.hidden_size, 1)
        self.duration = nn.Linear(config.hidden_size, 1)

    def forward(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Return fixed-slot predictions for one instrument.

        latent : Pooled and desire-conditioned latent vector.

        return : Instrument output logits and numerical predictions.
        """
        if latent.dim() != 2:
            raise ValueError("latent must have shape [batch, hidden_size]")

        batch_size = latent.shape[0]
        slots = latent.unsqueeze(1).expand(
            batch_size,
            self.output_events,
            latent.shape[1],
        ) + self.slot_embeddings.unsqueeze(0)
        slots = self.slot_mlp(slots)
        flat_slots = slots.reshape(
            batch_size * self.output_events,
            latent.shape[1],
        )

        return {
            "event_type": self.event_type(flat_slots).reshape(
                batch_size,
                self.output_events,
                -1,
            ),
            "pitch": self.pitch(flat_slots).reshape(
                batch_size,
                self.output_events,
                -1,
            ),
            "relative_time": torch.tanh(
                self.relative_time(flat_slots)
            ).reshape(batch_size, self.output_events, 1),
            "velocity": torch.tanh(
                self.velocity(flat_slots)
            ).reshape(batch_size, self.output_events, 1),
            "duration": torch.tanh(
                self.duration(flat_slots)
            ).reshape(batch_size, self.output_events, 1),
        }
