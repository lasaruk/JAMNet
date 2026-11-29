"""Tests for fixed-slot targets and the training loop."""

import unittest

import torch
from torch.utils.data import DataLoader
import tempfile

try:
    from .Constants import MAX_INPUT_EVENTS
    from .Discovery import load_dataset
    from .ModelConfig import ModelConfig
    from .TargetLoss import TargetLoss
    from .Trainer import Trainer
    from .TrainingConfig import TrainingConfig
    from .TrainingDataset import TrainingDataset
    from .TransformerNetwork import TransformerNetwork
    from .Checkpoint import Checkpoint
    from .TargetLoss import TargetLoss
except ImportError:
    from Constants import MAX_INPUT_EVENTS
    from Discovery import load_dataset
    from ModelConfig import ModelConfig
    from TargetLoss import TargetLoss
    from Trainer import Trainer
    from TrainingConfig import TrainingConfig
    from TrainingDataset import TrainingDataset
    from TransformerNetwork import TransformerNetwork
    from Checkpoint import Checkpoint
    from TargetLoss import TargetLoss


class TestTraining(unittest.TestCase):
    def test_training_dataset_target_shapes(self):
        """
        Load one target batch and verify fixed-slot target shapes.

        return : None.
        """
        entries = load_dataset("Training/Data", "Jazz", "Swing")
        dataset = TrainingDataset(
            "Training/Data",
            tune_entries=entries,
            seed=1,
        )
        sample = dataset[0]

        self.assertEqual(
            sample["event_features"].shape,
            (MAX_INPUT_EVENTS, 102),
        )
        self.assertEqual(sample["padding_mask"].shape, (MAX_INPUT_EVENTS,))
        for part in ("drums", "bass", "pad", "rhythm"):
            target = sample["targets"][part]
            self.assertEqual(target["event_type"].shape, (10,))
            self.assertEqual(target["pitch"].shape, (10,))
            self.assertEqual(target["valid"].shape, (10,))

    def test_weighted_target_loss(self):
        """
        Compute one weighted loss over valid and INVALID target slots.

        return : None.
        """
        config = ModelConfig(
            hidden_size=32,
            transformer_layers=1,
            attention_heads=4,
            mlp_size=64,
        )
        model = TransformerNetwork(config).eval()
        event_features = torch.zeros(2, 100, 102)
        padding_mask = torch.ones(2, 100, dtype=torch.bool)
        padding_mask[:, :3] = False
        desire_features = torch.zeros(2, 30)

        predictions = model(
            event_features,
            padding_mask,
            desire_features,
        )
        targets = {}
        for part in ("drums", "bass", "pad", "rhythm"):
            targets[part] = {
                "event_type": torch.zeros(2, 10, dtype=torch.long),
                "pitch": torch.zeros(2, 10, dtype=torch.long),
                "relative_time": torch.zeros(2, 10, 1),
                "velocity": torch.zeros(2, 10, 1),
                "duration": torch.zeros(2, 10, 1),
                "valid": torch.zeros(2, 10, dtype=torch.bool),
            }

        loss = TargetLoss()(predictions, targets)
        self.assertTrue(torch.isfinite(loss))

    def test_metrics_include_output_categories(self):
        """
        Verify category metrics are reported for every output attribute.

        return : None.
        """
        config = ModelConfig(
            hidden_size=32,
            transformer_layers=1,
            attention_heads=4,
            mlp_size=64,
        )
        model = TransformerNetwork(config).eval()
        event_features = torch.zeros(1, 100, 102)
        padding_mask = torch.ones(1, 100, dtype=torch.bool)
        padding_mask[:, 0] = False
        desire_features = torch.zeros(1, 30)
        predictions = model(event_features, padding_mask, desire_features)
        targets = {}
        for part in ("drums", "bass", "pad", "rhythm"):
            targets[part] = {
                "event_type": torch.zeros(1, 10, dtype=torch.long),
                "pitch": torch.zeros(1, 10, dtype=torch.long),
                "relative_time": torch.zeros(1, 10, 1),
                "velocity": torch.zeros(1, 10, 1),
                "duration": torch.zeros(1, 10, 1),
                "valid": torch.zeros(1, 10, dtype=torch.bool),
            }

        loss_function = TargetLoss()
        loss_function(predictions, targets)

        self.assertEqual(
            set(loss_function.last_breakdown),
            {
                "invalid",
                "event_type",
                "pitch",
                "relative_time",
                "velocity",
                "duration",
                "structural",
            },
        )

    def test_checkpoint_saves_only_better_loss(self):
        """
        Verify the best checkpoint is replaced only by a lower loss.

        return : None.
        """
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Checkpoint(directory)
            model = TransformerNetwork(
                ModelConfig(
                    hidden_size=32,
                    transformer_layers=1,
                    attention_heads=4,
                    mlp_size=64,
                )
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)

            first = checkpoint.save(1, model, optimizer, 2.0)
            second = checkpoint.save(2, model, optimizer, 1.5)
            worse = checkpoint.save(3, model, optimizer, 2.5)

            self.assertEqual(first, second)
            self.assertEqual(second, worse)
            restored = torch.load(
                second,
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(restored["epoch"], 2)

    def test_checkpoint_reuses_matching_architecture_weights(self):
        """
        Restore exact matching parameter names and shapes from a checkpoint.

        return : None.
        """
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Checkpoint(directory)
            model = TransformerNetwork(
                ModelConfig(
                    hidden_size=32,
                    transformer_layers=1,
                    attention_heads=4,
                    mlp_size=64,
                )
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
            path = checkpoint.save(1, model, optimizer, 1.0)

            replacement = TransformerNetwork(
                ModelConfig(
                    hidden_size=32,
                    transformer_layers=2,
                    attention_heads=4,
                    mlp_size=64,
                )
            )
            replacement_optimizer = torch.optim.AdamW(
                replacement.parameters(),
                lr=0.0001,
            )
            epoch = checkpoint.restore(
                path,
                replacement,
                replacement_optimizer,
            )

            self.assertEqual(epoch, 1)


if __name__ == "__main__":
    unittest.main()
