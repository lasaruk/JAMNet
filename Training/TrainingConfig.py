"""Configuration for JAMNet PyTorch training."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 4
    epochs: int = 100
    learning_rate: float = 0.0001
    validation_split: float = 0.15
    seed: int = 1
    checkpoint_directory: str = "Training/Checkpoints"
