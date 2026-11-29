"""Canonical tune representation."""

from dataclasses import dataclass

try:
    from .Track import Track
except ImportError:
    from Track import Track


@dataclass(frozen=True)
class Tune:
    name: str
    genre: str
    groove: str
    tracks: tuple[Track, ...]
    ignored_pitch_events: int = 0

    def to_dict(self) -> dict:
        """
        Convert the tune to the compact JSON representation.

        return : Compact JSON-compatible tune dictionary.
        """
        return {
            "name": self.name,
            "genre": self.genre,
            "groove": self.groove,
            "tracks": [track.to_dict() for track in self.tracks],
        }
