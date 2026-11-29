#!/usr/bin/env python3
"""Discover and load JAMNet training data."""

from __future__ import absolute_import

import argparse
import random
from pathlib import Path

try:
    from .Discovery import DiscoveryError, load_dataset
    from .SchemaError import SchemaError
    from .ModelConfig import ModelConfig
    from .TrainingConfig import TrainingConfig
    from .TrainingDataset import TrainingDataset
    from .Trainer import Trainer
    from .TransformerNetwork import TransformerNetwork
    from .Checkpoint import Checkpoint
except ImportError:
    from Discovery import DiscoveryError, load_dataset
    from SchemaError import SchemaError
    from ModelConfig import ModelConfig
    from TrainingConfig import TrainingConfig
    from TrainingDataset import TrainingDataset
    from Trainer import Trainer
    from TransformerNetwork import TransformerNetwork
    from Checkpoint import Checkpoint


def build_parser() -> argparse.ArgumentParser:
    """
    Build command-line arguments for training data discovery.

    return : Argument parser for training data discovery.
    """
    parser = argparse.ArgumentParser(description="Discover JAMNet training tunes")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent / "Data",
        help="Training data root (default: Training/Data)",
    )
    parser.add_argument("--genre", help="Exact genre folder name")
    parser.add_argument("--groove", help="Exact groove folder name")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--checkpoint-directory", default="Training/Checkpoints")
    parser.add_argument("--resume", type=Path)
    return parser


def main() -> int:
    """
    Discover tunes and print the matching dataset entries.

    return : Process exit status.
    """
    args = build_parser().parse_args()
    try:
        entries = load_dataset(args.data, args.genre, args.groove)
    except (DiscoveryError, SchemaError) as exc:
        print(f"error: {exc}")
        return 1

    if not entries:
        print("error: no tunes matched the requested genre and groove")
        return 1

    randomizer = random.Random(args.seed)
    shuffled_entries = list(entries)
    randomizer.shuffle(shuffled_entries)
    validation_count = max(1, int(len(shuffled_entries) * 0.15))
    if len(shuffled_entries) == 1:
        validation_count = 0
    validation_entries = tuple(shuffled_entries[:validation_count])
    training_entries = tuple(shuffled_entries[validation_count:])
    if not training_entries:
        print("error: validation split leaves no training tunes")
        return 1

    training_dataset = TrainingDataset(
        str(args.data),
        tune_entries=training_entries,
        seed=args.seed,
    )
    validation_dataset = TrainingDataset(
        str(args.data),
        tune_entries=validation_entries,
        seed=args.seed,
    )
    if len(validation_dataset) == 0:
        validation_dataset = training_dataset

    model_config = ModelConfig()
    training_config = TrainingConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        checkpoint_directory=args.checkpoint_directory,
    )
    model = TransformerNetwork(model_config)
    trainer = Trainer(
        model,
        training_config,
        training_dataset,
        validation_dataset,
    )

    checkpoint_manager = Checkpoint(args.checkpoint_directory)
    resume_path = args.resume
    if resume_path is None:
        resume_path = checkpoint_manager.find_best()

    if resume_path is not None:
        try:
            restored_epoch = checkpoint_manager.restore(
                resume_path,
                model,
                trainer.optimizer,
            )
            print(f"Restored epoch {restored_epoch}")
        except (FileNotFoundError, KeyError, RuntimeError) as exc:
            print(f"error: could not restore checkpoint: {exc}")
            return 1

    trainer.train()

    print(f"Data root: {args.data.resolve()}")
    print(f"Tunes loaded: {len(entries)}")
    for entry in entries:
        print(f"{entry.genre}/{entry.groove}/{entry.path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
