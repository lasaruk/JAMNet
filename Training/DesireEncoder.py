"""Encode desired and automatically detected accompaniment controls."""

from __future__ import annotations

import torch

try:
    from .Constants import MIN_BPM, MAX_BPM
    from .Desire import Desire
except ImportError:
    from Constants import MIN_BPM, MAX_BPM
    from Desire import Desire


class DesireEncoder:
    def __init__(self) -> None:
        """
        Initialize the fixed categorical desire vocabularies.
        """
        self.genres = ("EMPTY", "JAZZ", "POP", "FUNK", "LATIN")
        self.styles = ("EMPTY", "STRAIGHT", "SWING", "SHUFFLE")
        self.signatures = ("EMPTY", "2/4", "3/4", "4/4", "6/8", "5/4")
        self.variations = (
            "EMPTY",
            "SILENCE",
            "INTRO",
            "ENDING",
            "VERSE",
            "CHORUS",
            "BRIDGE",
            "FILL",
            "BREAK",
        )
        self.intensities = ("EMPTY", "SILENCE", "SOFT", "MODERATE", "HARD")

    def encode_category(
        self,
        value: str | None,
        vocabulary: tuple[str, ...],
    ) -> torch.Tensor:
        """
        value : Desired categorical value or None.
        vocabulary : Fixed vocabulary whose first entry represents EMPTY.

        return : One-hot categorical vector.
        """
        category = "EMPTY" if value is None else value.upper()
        if category not in vocabulary:
            raise ValueError(f"unsupported desire category: {category}")
        return torch.zeros(len(vocabulary), dtype=torch.float32).scatter(
            0, torch.tensor([vocabulary.index(category)]), 1.0
        )

    def encode_bpm(self, bpm: float | None) -> torch.Tensor:
        """
        bpm : Desired BPM or None.

        return : Scalar BPM normalized from -1 to 1, or zero for EMPTY.
        """
        if bpm is None:
            return torch.tensor([0.0], dtype=torch.float32)
        if bpm < MIN_BPM or bpm > MAX_BPM:
            raise ValueError(f"BPM outside supported range: {bpm}")
        encoded = 2.0 * (bpm - MIN_BPM) / (MAX_BPM - MIN_BPM) - 1.0
        return torch.tensor([encoded], dtype=torch.float32)

    def encode(self, desire: Desire) -> torch.Tensor:
        """
        desire : Desired accompaniment controls.

        return : Fixed-width desire feature vector.
        """
        return torch.cat(
            (
                self.encode_category(desire.genre, self.genres),
                self.encode_category(desire.style, self.styles),
                self.encode_category(desire.signature, self.signatures),
                self.encode_bpm(desire.bpm),
                self.encode_category(desire.variation, self.variations),
                self.encode_category(desire.intensity, self.intensities),
            )
        )
