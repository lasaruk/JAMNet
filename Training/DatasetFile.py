"""Discovered training tune descriptor."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetFile:
    genre: str
    groove: str
    tune_name: str
    path: Path
