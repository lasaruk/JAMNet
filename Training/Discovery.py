"""Discovery and loading for JAMNet JSON training data."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

try:
    from .Schema import SchemaError, Tune, load_tune
    from .DatasetFile import DatasetFile
    from .DiscoveryError import DiscoveryError
except ImportError:
    from Schema import SchemaError, Tune, load_tune
    from DatasetFile import DatasetFile
    from DiscoveryError import DiscoveryError


def discover_files(data_root: str | Path) -> tuple[DatasetFile, ...]:
    """
    Discover valid tune files below a genre and groove directory hierarchy.

    data_root : Root directory containing genre folders.

    return : Discovered tune file descriptors.
    """
    root = Path(data_root)
    if not root.is_dir():
        raise DiscoveryError(f"data root is not a directory: {root}")

    discovered: list[DatasetFile] = []

    # Folder names are exact case-sensitive genre and groove identifiers.
    for genre_dir in sorted(root.iterdir(), key=lambda path: path.name):
        if genre_dir.name.startswith(".") or not genre_dir.is_dir():
            continue
        for groove_dir in sorted(genre_dir.iterdir(), key=lambda path: path.name):
            if groove_dir.name.startswith(".") or not groove_dir.is_dir():
                continue
            for json_path in sorted(groove_dir.glob("*.json"), key=lambda path: path.name):
                if json_path.name.startswith("."):
                    continue
                try:
                    tune = load_tune(json_path)
                except (SchemaError, KeyError, ValueError) as exc:
                    raise DiscoveryError(f"invalid tune file {json_path}: {exc}") from exc

                # Tune names are identical to their JSON file stems.
                tune_name = json_path.stem
                if tune_name != tune.name:
                    raise DiscoveryError(
                        f"file name must exactly match tune name: "
                        f"{json_path} has name {tune_name!r}, JSON name is {tune.name!r}"
                    )
                if genre_dir.name != tune.genre:
                    raise DiscoveryError(
                        f"genre folder must exactly match tune genre: "
                        f"{genre_dir.name!r} != {tune.genre!r} in {json_path}"
                    )
                if groove_dir.name != tune.groove:
                    raise DiscoveryError(
                        f"groove folder must exactly match tune groove: "
                        f"{groove_dir.name!r} != {tune.groove!r} in {json_path}"
                    )

                discovered.append(
                    DatasetFile(
                        genre=genre_dir.name,
                        groove=groove_dir.name,
                        tune_name=tune_name,
                        path=json_path,
                    )
                )

    if not discovered:
        raise DiscoveryError(f"no JSON tune files found under {root}")
    return tuple(discovered)


def load_dataset(
    data_root: str | Path,
    genre: str | None = None,
    groove: str | None = None,
) -> tuple[DatasetFile, ...]:
    """
    Discover and filter tune files by exact genre and groove names.

    data_root : Root directory containing genre folders.
    genre : Optional exact genre folder name.
    groove : Optional exact groove folder name.

    return : Matching tune file descriptors.
    """
    discovered = discover_files(data_root)
    return tuple(
        entry
        for entry in discovered
        if (genre is None or entry.genre == genre)
        and (groove is None or entry.groove == groove)
    )


def iter_dataset(data_root: str | Path) -> Iterator[tuple[DatasetFile, Tune]]:
    """
    Iterate through discovered tune descriptors and loaded tunes.

    data_root : Root directory containing genre folders.

    return : Iterator over tune file descriptors and loaded tunes.
    """
    for entry in discover_files(data_root):
        yield entry, load_tune(entry.path)
