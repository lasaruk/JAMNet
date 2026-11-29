"""Canonical track representation."""

from dataclasses import dataclass
from typing import Optional

try:
    from .Event import Event
except ImportError:
    from Event import Event


@dataclass(frozen=True)
class Track:
    name: str
    part: str
    instrument: str
    volume: int
    events: tuple[Event, ...]
    channel: Optional[int] = None
    playback: Optional[int] = None
    record: Optional[int] = None

    def to_dict(self) -> dict:
        """
        Convert the track to the compact JSON representation.

        return : Compact JSON-compatible track dictionary.
        """
        result = {
            "name": self.name,
            "part": self.part,
            "instrument": self.instrument,
            "volume": self.volume,
            "events": [event.to_dict() for event in self.events],
        }
        for name in ("channel", "playback", "record"):
            value = getattr(self, name)
            if value is not None:
                result[name] = value
        return result
