"""PyTorch dataset for fixed-window JAMNet training samples."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

try:
    from .Augmentation import Augmentation
    from .Desire import Desire
    from .DesireEncoder import DesireEncoder
    from .EventEncoder import EventEncoder
    from .Constants import (
        MAX_INPUT_EVENTS,
        MAX_OUTPUT_EVENTS,
        MAX_PITCH,
        MIN_PITCH,
    )
    from .Discovery import iter_dataset
    from .SampleExtractor import SampleExtractor
    from .Tune import Tune
    from .Schema import load_tune
except ImportError:
    from Augmentation import Augmentation
    from Desire import Desire
    from DesireEncoder import DesireEncoder
    from EventEncoder import EventEncoder
    from Constants import (
        MAX_INPUT_EVENTS,
        MAX_OUTPUT_EVENTS,
        MAX_PITCH,
        MIN_PITCH,
    )
    from Discovery import iter_dataset
    from SampleExtractor import SampleExtractor
    from Tune import Tune
    from Schema import load_tune


class TrainingDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        tune_entries: tuple = (),
        seed: int = 1,
    ) -> None:
        """
        data_root : Root directory containing genre and groove folders.
        tune_entries : Optional preselected tune descriptors.
        seed : Seed used for augmentation and target sampling.
        """
        if tune_entries:
            entries_and_tunes = tuple(
                (entry, load_tune(entry.path))
                for entry in tune_entries
            )
        else:
            entries_and_tunes = tuple(iter_dataset(data_root))

        self.tunes = tuple(tune for _, tune in entries_and_tunes)
        self.augmentation = Augmentation(seed=seed)
        self.extractor = SampleExtractor()
        self.event_encoder = EventEncoder()
        self.desire_encoder = DesireEncoder()
        self.reference_times = []

        for tune_index, tune in enumerate(self.tunes):
            duration = max(
                event.time
                for track in tune.tracks
                for event in track.events
            )
            times = [
                10.0 + step * 2.0
                for step in range(
                    max(1, int((duration - 12.0) // 2.0) + 1)
                )
                if 10.0 + step * 2.0 < duration - 2.0
            ]
            if not times:
                times = [duration / 2.0]
            self.reference_times.extend(
                (tune_index, tune, reference_time)
                for reference_time in times
            )

    def __len__(self) -> int:
        """
        return : Number of available training moments.
        """
        return len(self.reference_times)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """
        index : Dataset sample index.

        return : Batch-compatible encoded input and target tensors.
        """
        _, tune, reference_time = self.reference_times[index]
        augmented = self.augmentation.augment(tune)
        sample = self.extractor.extract(
            augmented,
            current_time=reference_time,
        )

        event_features = torch.zeros(
            MAX_INPUT_EVENTS,
            102,
            dtype=torch.float32,
        )
        padding_mask = torch.ones(
            MAX_INPUT_EVENTS,
            dtype=torch.bool,
        )
        for position, (part, event) in enumerate(sample.input_events):
            event_features[position] = self.event_encoder.encode(
                event,
                part.lower(),
                reference_time,
            )
            padding_mask[position] = False

        targets = {}
        event_type_ids = {
            "INVALID": 0,
            "NOTE_ON": 1,
            "NOTE_OFF": 2,
            "CHORD": 3,
            "BEAT": 4,
            "VARIATION": 5,
        }
        for part in ("drums", "bass", "pad", "rhythm"):
            events = sample.target_events[part]
            event_types = torch.zeros(MAX_OUTPUT_EVENTS, dtype=torch.long)
            pitches = torch.zeros(MAX_OUTPUT_EVENTS, dtype=torch.long)
            relative_times = torch.zeros(MAX_OUTPUT_EVENTS, 1)
            velocities = torch.zeros(MAX_OUTPUT_EVENTS, 1)
            durations = torch.zeros(MAX_OUTPUT_EVENTS, 1)
            valid = torch.zeros(MAX_OUTPUT_EVENTS, dtype=torch.bool)

            for slot, event in enumerate(events):
                event_types[slot] = event_type_ids[event.type]
                if event.pitch is not None:
                    pitches[slot] = event.pitch - MIN_PITCH
                if event.velocity is not None:
                    velocities[slot, 0] = event.velocity / 127.0 * 2.0 - 1.0
                if event.duration is not None:
                    durations[slot, 0] = event.duration / 10.0 * 2.0 - 1.0
                relative_times[slot, 0] = torch.tanh(
                    torch.tensor(event.time - reference_time)
                ).item()
                valid[slot] = True

            targets[part] = {
                "event_type": event_types,
                "pitch": pitches,
                "relative_time": relative_times,
                "velocity": velocities,
                "duration": durations,
                "valid": valid,
            }

        desire_features = self.desire_encoder.encode(Desire())
        return {
            "event_features": event_features,
            "padding_mask": padding_mask,
            "desire_features": desire_features,
            "targets": targets,
        }
