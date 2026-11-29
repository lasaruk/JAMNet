"""Encode canonical events into transformer input features."""

from __future__ import annotations

import torch

try:
    from .Constants import (
        MAX_PITCH_DIMENSION,
        MAX_DURATION,
        MIN_PITCH,
        TIME_STRETCH,
    )
    from .Event import Event
except ImportError:
    from Constants import (
        MAX_PITCH_DIMENSION,
        MAX_DURATION,
        MIN_PITCH,
        TIME_STRETCH,
    )
    from Event import Event


class EventEncoder:
    def __init__(self) -> None:
        """
        Initialize categorical encodings shared by all event parts.
        """
        self.parts = ("HUMAN", "DRUMS", "BASS", "PAD", "RHYTHM")
        self.types = ("INVALID", "NOTE_ON", "NOTE_OFF", "CHORD", "BEAT", "VARIATION")

    def encode_part(self, part: str) -> torch.Tensor:
        """
        part : Canonical event part.

        return : One-hot part vector.
        """
        part = part.upper()
        if part not in self.parts:
            raise ValueError(f"unsupported event part: {part}")
        return torch.zeros(len(self.parts), dtype=torch.float32).scatter(
            0, torch.tensor([self.parts.index(part)]), 1.0
        )

    def encode_type(self, event_type: str) -> torch.Tensor:
        """
        event_type : Canonical network event type.

        return : One-hot event-type vector.
        """
        event_type = event_type.upper()
        if event_type not in self.types:
            raise ValueError(f"unsupported event type: {event_type}")
        return torch.zeros(len(self.types), dtype=torch.float32).scatter(
            0, torch.tensor([self.types.index(event_type)]), 1.0
        )

    def encode_pitch(self, pitch: int | None) -> torch.Tensor:
        """
        pitch : MIDI pitch in the supported piano-key range.

        return : One-hot pitch vector or the all-zero empty vector.
        """
        result = torch.zeros(MAX_PITCH_DIMENSION, dtype=torch.float32)
        if pitch is None:
            return result
        if pitch < MIN_PITCH or pitch >= MIN_PITCH + MAX_PITCH_DIMENSION:
            raise ValueError(f"pitch outside supported range: {pitch}")
        result[pitch - MIN_PITCH] = 1.0
        return result

    def encode_time(self, relative_seconds: float) -> torch.Tensor:
        """
        relative_seconds : Event time minus the current reference time.

        return : Scalar time encoded with tanh.
        """
        import math

        return torch.tensor(
            [math.tanh(TIME_STRETCH * relative_seconds)],
            dtype=torch.float32,
        )

    def encode_velocity(self, velocity: int | None) -> torch.Tensor:
        """
        velocity : MIDI velocity in the range 0 through 127.

        return : Scalar velocity normalized from -1 to 1.
        """
        if velocity is None:
            return torch.tensor([0.0], dtype=torch.float32)
        if velocity < 0 or velocity > 127:
            raise ValueError(f"velocity outside supported range: {velocity}")
        return torch.tensor([velocity / 127.0 * 2.0 - 1.0], dtype=torch.float32)

    def encode_duration(self, duration: float | None) -> torch.Tensor:
        """
        duration : Event duration in seconds.

        return : Scalar duration normalized from -1 to 1.
        """
        if duration is None:
            return torch.tensor([0.0], dtype=torch.float32)
        if duration < 0 or duration > MAX_DURATION:
            raise ValueError(f"duration outside supported range: {duration}")
        return torch.tensor([duration / MAX_DURATION * 2.0 - 1.0], dtype=torch.float32)

    def encode(self, event: Event, part: str, current_time: float) -> torch.Tensor:
        """
        event : Canonical event to encode.
        part : Event part used for the part one-hot vector.
        current_time : Global reference time in seconds.

        return : Concatenated event feature vector.
        """
        return torch.cat(
            (
                self.encode_part(part),
                self.encode_type(event.type),
                self.encode_pitch(event.pitch),
                self.encode_time(event.time - current_time),
                self.encode_velocity(event.velocity),
                self.encode_duration(event.duration),
            )
        )
