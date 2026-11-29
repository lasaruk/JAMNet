"""Canonical desire representation."""

from dataclasses import dataclass
from typing import Optional

try:
    from .SchemaError import SchemaError
    from .Schema import MIN_BPM, MAX_BPM
except ImportError:
    from SchemaError import SchemaError
    from Schema import MIN_BPM, MAX_BPM


@dataclass(frozen=True)
class Desire:
    genre: Optional[str] = None
    style: Optional[str] = None
    signature: Optional[str] = None
    bpm: Optional[float] = None
    variation: Optional[str] = None
    intensity: Optional[str] = None

    def __post_init__(self) -> None:
        """
        Validate categorical and numerical desire values.
        """
        categorical_values = {
            "genre": (self.genre, frozenset({"JAZZ", "POP", "FUNK", "LATIN"})),
            "style": (self.style, frozenset({"STRAIGHT", "SWING", "SHUFFLE"})),
            "signature": (self.signature, frozenset({"2/4", "3/4", "4/4", "6/8", "5/4"})),
            "variation": (
                self.variation,
                frozenset({"SILENCE", "INTRO", "ENDING", "VERSE", "CHORUS", "BRIDGE", "FILL", "BREAK"}),
            ),
            "intensity": (
                self.intensity,
                frozenset({"SILENCE", "SOFT", "MODERATE", "HARD"}),
            ),
        }
        for name, (value, allowed) in categorical_values.items():
            if value is not None and value not in allowed:
                raise SchemaError(f"unsupported desire {name}: {value}")
        if self.bpm is not None:
            if isinstance(self.bpm, bool) or not isinstance(self.bpm, (int, float)):
                raise SchemaError("desire BPM must be a number")
            if not MIN_BPM <= float(self.bpm) <= MAX_BPM:
                raise SchemaError(f"desire BPM must be between {MIN_BPM} and {MAX_BPM}")

    def normalized_bpm(self) -> Optional[float]:
        """
        Normalize BPM for network input.

        return : BPM normalized from -1 to 1, or None for an empty desire.
        """
        if self.bpm is None:
            return None
        return 2.0 * (self.bpm - MIN_BPM) / (MAX_BPM - MIN_BPM) - 1.0

    def to_dict(self) -> dict:
        """
        Convert the desire to a dictionary with None representing empty values.

        return : Desire dictionary with empty values represented by None.
        """
        return {
            "genre": self.genre,
            "style": self.style,
            "signature": self.signature,
            "bpm": self.bpm,
            "variation": self.variation,
            "intensity": self.intensity,
        }
