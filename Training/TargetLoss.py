"""Weighted fixed-slot training loss."""

import torch
from torch import nn


class TargetLoss(nn.Module):
    def __init__(self) -> None:
        """
        Configure weighted categorical and numerical losses.
        """
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss(reduction="mean")
        self.huber = nn.SmoothL1Loss(reduction="none")
        self.invalid_weight = 1.0
        self.event_type_weight = 1.0
        self.pitch_weight = 2.0
        self.time_weight = 2.0
        self.velocity_weight = 1.0
        self.duration_weight = 1.0
        self.last_breakdown = {}

    def breakdown(
        self,
        predictions: dict[str, dict[str, torch.Tensor]],
        targets: dict[str, dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """
        Calculate separated output attribute losses.

        predictions : Fixed-slot predictions for all instruments.
        targets : Fixed-slot targets for all instruments.

        return : Weighted loss value for each output attribute.
        """
        breakdown = {
            "invalid": [],
            "event_type": [],
            "pitch": [],
            "relative_time": [],
            "velocity": [],
            "duration": [],
            "structural": [],
        }

        for part in ("drums", "bass", "pad", "rhythm"):
            prediction = predictions[part]
            target = targets[part]
            valid = target["valid"]

            event_type_loss = self.cross_entropy(
                prediction["event_type"].reshape(-1, 6),
                target["event_type"].reshape(-1),
            )
            breakdown["invalid"].append(
                self.invalid_weight * event_type_loss.detach()
            )
            breakdown["event_type"].append(
                self.event_type_weight * event_type_loss.detach()
            )

            if valid.any():
                pitch_loss = self.cross_entropy(
                    prediction["pitch"][valid],
                    target["pitch"][valid],
                )
                breakdown["pitch"].append(
                    self.pitch_weight * pitch_loss.detach()
                )

                time_loss = self.huber(
                    prediction["relative_time"][valid],
                    target["relative_time"][valid].to(
                        prediction["relative_time"].dtype
                    ),
                ).mean()
                breakdown["relative_time"].append(
                    self.time_weight * time_loss.detach()
                )

                velocity_loss = self.huber(
                    prediction["velocity"][valid],
                    target["velocity"][valid].to(
                        prediction["velocity"].dtype
                    ),
                ).mean()
                breakdown["velocity"].append(
                    self.velocity_weight * velocity_loss.detach()
                )

                duration_loss = self.huber(
                    prediction["duration"][valid],
                    target["duration"][valid].to(
                        prediction["duration"].dtype
                    ),
                ).mean()
                breakdown["duration"].append(
                    self.duration_weight * duration_loss.detach()
                )

        result = {}
        for name, values in breakdown.items():
            if values:
                result[name] = torch.stack(values).max()
            else:
                result[name] = torch.tensor(0.0)
        return result

    def forward(
        self,
        predictions: dict[str, dict[str, torch.Tensor]],
        targets: dict[str, dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """
        predictions : Fixed-slot predictions for all instruments.
        targets : Fixed-slot targets for all instruments.

        return : Weighted scalar training loss.
        """
        losses: list[torch.Tensor] = []
        breakdown = self.breakdown(predictions, targets)

        for part in ("drums", "bass", "pad", "rhythm"):
            prediction = predictions[part]
            target = targets[part]
            valid = target["valid"]

            event_type_loss = self.cross_entropy(
                prediction["event_type"].reshape(-1, 6),
                target["event_type"].reshape(-1),
            )
            losses.append(
                (self.event_type_weight + self.invalid_weight)
                * event_type_loss
            )

            if valid.any():
                pitch_loss = self.cross_entropy(
                    prediction["pitch"][valid],
                    target["pitch"][valid],
                )
                losses.append(self.pitch_weight * pitch_loss)

                time_loss = self.huber(
                    prediction["relative_time"][valid],
                    target["relative_time"][valid].to(
                        prediction["relative_time"].dtype
                    ),
                ).mean()
                losses.append(self.time_weight * time_loss)

                velocity_loss = self.huber(
                    prediction["velocity"][valid],
                    target["velocity"][valid].to(
                        prediction["velocity"].dtype
                    ),
                ).mean()
                losses.append(self.velocity_weight * velocity_loss)

                duration_loss = self.huber(
                    prediction["duration"][valid],
                    target["duration"][valid].to(
                        prediction["duration"].dtype
                    ),
                ).mean()
                losses.append(self.duration_weight * duration_loss)

        if not losses:
            raise ValueError("training loss contains no components")
        total_loss = torch.stack(losses).mean()
        self.last_breakdown = breakdown
        return total_loss
