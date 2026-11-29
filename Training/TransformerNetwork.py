"""JAMNet time-based transformer network."""

from __future__ import annotations

import torch
from torch import nn

try:
    from .ModelConfig import ModelConfig
    from .EventEncoderMLP import EventEncoderMLP
    from .InstrumentHead import InstrumentHead
except ImportError:
    from ModelConfig import ModelConfig
    from EventEncoderMLP import EventEncoderMLP
    from InstrumentHead import InstrumentHead


class TransformerNetwork(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        """
        Configure the transformer and instrument-specific prediction heads.

        config : Optional model configuration.
        """
        super().__init__()
        self.config = config or ModelConfig()

        self.event_encoder = EventEncoderMLP(self.config)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.hidden_size,
            nhead=self.config.attention_heads,
            dim_feedforward=self.config.mlp_size,
            batch_first=True,
            activation="gelu",
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.config.transformer_layers,
            enable_nested_tensor=False,
        )

        self.attention_pool = nn.Linear(self.config.hidden_size, 1)
        self.desire_projection = nn.Sequential(
            nn.Linear(self.config.desire_feature_size, self.config.hidden_size),
            nn.GELU(),
            nn.Linear(self.config.hidden_size, self.config.hidden_size),
        )
        self.latent_mlp = nn.Sequential(
            nn.Linear(self.config.hidden_size, self.config.hidden_size),
            nn.GELU(),
            nn.Linear(self.config.hidden_size, self.config.hidden_size),
        )

        self.drums = InstrumentHead(self.config)
        self.bass = InstrumentHead(self.config)
        self.pad = InstrumentHead(self.config)
        self.rhythm = InstrumentHead(self.config)

    def forward(
        self,
        event_features: torch.Tensor,
        padding_mask: torch.Tensor,
        desire_features: torch.Tensor,
    ) -> dict[str, dict[str, torch.Tensor]]:
        """
        Predict fixed accompaniment event slots from input events and desire.

        event_features : Shape [batch, input_events, event_feature_size].
        padding_mask : Boolean mask where True marks padded events.
        desire_features : Shape [batch, desire_feature_size].

        return : Four instrument head output dictionaries.
        """
        effective_padding_mask = padding_mask.clone()
        all_padded = effective_padding_mask.all(dim=1)
        effective_padding_mask[:, 0] = torch.logical_and(
            effective_padding_mask[:, 0],
            ~all_padded,
        )

        tokens = self.event_encoder(event_features)
        transformer_output = self.transformer(
            tokens,
            src_key_padding_mask=effective_padding_mask,
        )

        token_mask = (~effective_padding_mask).unsqueeze(-1).to(transformer_output.dtype)
        attention_logits = self.attention_pool(transformer_output).squeeze(-1)
        attention_logits = attention_logits.masked_fill(
            effective_padding_mask,
            torch.finfo(attention_logits.dtype).min,
        )
        attention_logits = attention_logits - attention_logits.max(
            dim=1,
            keepdim=True,
        ).values
        attention_weights = torch.softmax(attention_logits, dim=1)
        attention_weights = attention_weights.unsqueeze(-1) * token_mask
        pooled = (transformer_output * attention_weights).sum(dim=1)

        conditioned = pooled + self.desire_projection(desire_features)
        latent = self.latent_mlp(conditioned)

        return {
            "drums": self.drums(latent),
            "bass": self.bass(latent),
            "pad": self.pad(latent),
            "rhythm": self.rhythm(latent),
        }
