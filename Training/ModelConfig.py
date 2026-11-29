"""Configuration for the JAMNet transformer model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int = 256
    transformer_layers: int = 4
    attention_heads: int = 8
    mlp_size: int = 1024
    input_events: int = 100
    output_events: int = 10
    event_feature_size: int = 102
    desire_feature_size: int = 30
    pitch_classes: int = 88
    event_type_classes: int = 6
