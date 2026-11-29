"""PyTorch training and validation loop."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:
    from .Checkpoint import Checkpoint
    from .TargetLoss import TargetLoss
    from .TrainingConfig import TrainingConfig
    from .TransformerNetwork import TransformerNetwork
except ImportError:
    from Checkpoint import Checkpoint
    from TargetLoss import TargetLoss
    from TrainingConfig import TrainingConfig
    from TransformerNetwork import TransformerNetwork


class Trainer:
    def __init__(
        self,
        model: TransformerNetwork,
        config: TrainingConfig,
        train_dataset,
        validation_dataset,
        device: str | None = None,
    ) -> None:
        """
        model : Transformer network to train.
        config : Training configuration.
        train_dataset : Training dataset.
        validation_dataset : Validation dataset.
        device : Optional torch device name.
        """
        self.model = model
        self.config = config
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
        )
        self.loss_function = TargetLoss()
        self.checkpoint = Checkpoint(config.checkpoint_directory)
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
        )
        self.validation_loader = DataLoader(
            validation_dataset,
            batch_size=config.batch_size,
            shuffle=False,
        )

    def move_targets_to_device(
        self,
        targets: dict[str, dict[str, torch.Tensor]],
    ) -> dict[str, dict[str, torch.Tensor]]:
        """
        targets : Nested target dictionaries.

        return : Targets moved to the selected torch device.
        """
        return {
            part: {
                name: value.to(self.device)
                for name, value in values.items()
            }
            for part, values in targets.items()
        }

    def train_epoch(self) -> float:
        """
        return : Mean training loss.
        """
        self.model.train()
        losses: list[float] = []
        category_losses = {
            name: 0.0
            for name in (
                "invalid",
                "event_type",
                "pitch",
                "relative_time",
                "velocity",
                "duration",
                "structural",
            )
        }
        for batch in self.train_loader:
            event_features = batch["event_features"].to(self.device)
            padding_mask = batch["padding_mask"].to(self.device)
            desire_features = batch["desire_features"].to(self.device)
            targets = self.move_targets_to_device(batch["targets"])

            self.optimizer.zero_grad(set_to_none=True)
            predictions = self.model(
                event_features,
                padding_mask,
                desire_features,
            )
            loss = self.loss_function(predictions, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            losses.append(float(loss.detach().cpu()))
            for name, value in self.loss_function.last_breakdown.items():
                category_losses[name] = max(
                    category_losses[name],
                    float(value.detach().cpu()),
                )
        self.last_training_metrics = category_losses
        return sum(losses) / max(1, len(losses))

    def validate_epoch(self) -> float:
        """
        return : Mean validation loss.
        """
        self.model.eval()
        losses: list[float] = []
        category_losses = {
            name: 0.0
            for name in (
                "invalid",
                "event_type",
                "pitch",
                "relative_time",
                "velocity",
                "duration",
                "structural",
            )
        }
        with torch.no_grad():
            for batch in self.validation_loader:
                event_features = batch["event_features"].to(self.device)
                padding_mask = batch["padding_mask"].to(self.device)
                desire_features = batch["desire_features"].to(self.device)
                targets = self.move_targets_to_device(batch["targets"])
                predictions = self.model(
                    event_features,
                    padding_mask,
                    desire_features,
                )
                losses.append(
                    float(
                        self.loss_function(predictions, targets)
                        .detach()
                        .cpu()
                    )
                )
                for name, value in self.loss_function.last_breakdown.items():
                    category_losses[name] = max(
                        category_losses[name],
                        float(value.detach().cpu()),
                    )
        self.last_validation_metrics = category_losses
        return sum(losses) / max(1, len(losses))

    def train(self) -> float:
        """
        return : Final validation loss.
        """
        validation_loss = float("inf")
        for epoch in range(1, self.config.epochs + 1):
            training_loss = self.train_epoch()
            validation_loss = self.validate_epoch()
            print(
                f"Epoch {epoch}: "
                f"train_loss={training_loss:.6f} "
                f"validation_loss={validation_loss:.6f}"
            )
            print(
                "  category_max="
                + ", ".join(
                    f"{name}={value:.6f}"
                    for name, value in self.last_validation_metrics.items()
                )
            )
            self.checkpoint.save(
                epoch,
                self.model,
                self.optimizer,
                validation_loss,
            )
        return validation_loss
