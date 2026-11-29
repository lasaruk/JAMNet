"""Windowed training sample representation."""

from dataclasses import dataclass

try:
    from .Event import Event
except ImportError:
    from Event import Event


@dataclass(frozen=True)
class Sample:
    current_time: float
    scale_semitones: int
    bpm_delta: float
    input_events: tuple[tuple[str, Event], ...]
    target_events: dict[str, tuple[Event, ...]]
