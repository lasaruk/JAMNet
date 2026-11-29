"""Canonical network event representation."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Event:
    time: float
    type: str
    pitch: Optional[int] = None
    velocity: Optional[int] = None
    duration: Optional[float] = None
    phrase: Optional[str] = None
    chord: Optional[str] = None
    position: Optional[int] = None
    bar: Optional[int] = None
    bpm: Optional[float] = None
    signature: Optional[str] = None
    beat: Optional[int] = None
    variation: Optional[str] = None
    intensity: Optional[str] = None

    def to_dict(self) -> dict:
        """
        Convert the event to the compact JSON representation.

        return : Compact JSON-compatible event dictionary.
        """
        json_type = {
            "NOTE_ON": "on",
            "NOTE_OFF": "off",
            "CHORD": "chord",
            "BEAT": "beat",
            "VARIATION": "variation",
        }.get(self.type, self.type)
        result = {"time": self.time, "type": json_type}
        for name in (
            "pitch",
            "velocity",
            "duration",
            "phrase",
            "chord",
            "position",
            "bar",
            "bpm",
            "signature",
            "beat",
            "variation",
            "intensity",
        ):
            value = getattr(self, name)
            if value is not None:
                result[name] = value
        return result
