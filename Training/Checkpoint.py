"""Save and restore JAMNet training checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch


class Checkpoint:
    def __init__(self, directory: str = "Training/Checkpoints") -> None:
        """
        directory : Directory used for checkpoint files.
        """
        self.directory = Path(directory)

    def save(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        loss: float,
    ) -> Path:
        """
        epoch : Completed epoch number.
        model : PyTorch model to save.
        optimizer : Optimizer state to save.
        loss : Validation or training loss.

        return : Path of the saved checkpoint.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "Best.pt"
        previous_loss = float("inf")
        if path.exists():
            try:
                previous = torch.load(
                    path,
                    map_location="cpu",
                    weights_only=False,
                )
                previous_loss = float(previous.get("loss", float("inf")))
            except (OSError, RuntimeError, KeyError):
                previous_loss = float("inf")
        if loss >= previous_loss:
            return path

        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "loss": loss,
            },
            path,
        )
        return path

    def restore(
        self,
        path: str | Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> int:
        """
        path : Checkpoint file path.
        model : Model receiving restored parameters.
        optimizer : Optimizer receiving restored state.

        return : Epoch number stored in the checkpoint.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model_state = model.state_dict()
        checkpoint_state = checkpoint["model_state"]
        compatible = set(model_state) == set(checkpoint_state)
        reused = 0

        for name, value in model_state.items():
            checkpoint_value = checkpoint_state.get(name)
            if (
                checkpoint_value is not None
                and checkpoint_value.shape == value.shape
            ):
                model_state[name] = checkpoint_value
                reused += 1
            compatible = compatible and (
                checkpoint_value is not None
                and checkpoint_value.shape == value.shape
            )
        model.load_state_dict(model_state)

        if compatible:
            optimizer_state = checkpoint.get("optimizer_state")
            if optimizer_state is not None:
                optimizer.load_state_dict(optimizer_state)
        return int(checkpoint["epoch"])

    def find_best(self) -> Path | None:
        """
        return : Best checkpoint path or None.
        """
        path = self.directory / "Best.pt"
        if path.exists():
            return path
        return None
