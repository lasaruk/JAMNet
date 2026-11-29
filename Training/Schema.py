"""Canonical loading and validation of JAMNet JSON training data."""

from __future__ import annotations

import json
from pathlib import Path

try:
    from .Constants import (
        MIN_PITCH,
        MAX_PITCH,
        MAX_DURATION,
        MIN_BPM,
        MAX_BPM,
    )
    from .Event import Event
    from .Track import Track
    from .Tune import Tune
    from .SchemaError import SchemaError
except ImportError:
    from Constants import (
        MIN_PITCH,
        MAX_PITCH,
        MAX_DURATION,
        MIN_BPM,
        MAX_BPM,
    )
    from Event import Event
    from Track import Track
    from Tune import Tune
    from SchemaError import SchemaError


VALID_PARTS = frozenset({"all", "human", "drums", "bass", "pad", "rhythm"})
VALID_JSON_TYPES = frozenset({"on", "off", "chord", "beat", "variation"})


def normalize_json_event_type(event_type: str) -> str:
    """
    Convert one compact JSON event type to its canonical network name.

    event_type : Compact JSON event type.

    return : Canonical network event type.
    """
    mapping = {
        "on": "NOTE_ON",
        "off": "NOTE_OFF",
        "chord": "CHORD",
        "beat": "BEAT",
        "variation": "VARIATION",
    }
    if event_type not in mapping:
        raise SchemaError(f"unsupported event type: {event_type}")
    return mapping[event_type]


def require_number(value: object, field: str) -> float:
    """
    Validate that an object is a finite number.

    value : Value to validate.
    field : Name used in validation errors.

    return : Finite floating-point value.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaError(f"{field} must be a number")
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise SchemaError(f"{field} must be finite")
    return number


def derive_durations(events: list[dict], channel: int | None = None) -> list[dict]:
    """
    Derive note durations within one track and MIDI channel.

    events : Chronological compact JSON note events.
    channel : Optional MIDI channel containing the events.

    return : Event dictionaries containing derived durations.
    """
    result = [dict(event) for event in events]
    active: dict[int, list[int]] = {}
    note_off: dict[int, list[int]] = {}

    # Pair NOTE_ON and NOTE_OFF events independently for each pitch.
    for index, event in enumerate(result):
        pitch = event.get("pitch")
        if not isinstance(pitch, int) or pitch < MIN_PITCH or pitch > MAX_PITCH:
            continue
        if event["type"] == "on":
            active.setdefault(pitch, []).append(index)
        elif event["type"] == "off":
            note_off.setdefault(pitch, []).append(index)

    # Duration for NOTE_ON is the time until the matching NOTE_OFF.
    for pitch, on_indices in active.items():
        off_indices = note_off.get(pitch, [])
        off_cursor = 0
        for on_index in on_indices:
            on_time = result[on_index]["time"]
            while off_cursor < len(off_indices) and result[off_indices[off_cursor]]["time"] < on_time:
                off_cursor += 1
            if off_cursor < len(off_indices):
                off_index = off_indices[off_cursor]
                off_cursor += 1
                duration = result[off_index]["time"] - on_time
                result[on_index]["duration"] = max(0.0, min(duration, MAX_DURATION))

    # Duration for NOTE_OFF is the time until the next NOTE_ON of the same pitch.
    for pitch, off_indices in note_off.items():
        on_indices = active.get(pitch, [])
        on_cursor = 0
        for off_index in off_indices:
            off_time = result[off_index]["time"]
            while on_cursor < len(on_indices) and result[on_indices[on_cursor]]["time"] <= off_time:
                on_cursor += 1
            if on_cursor < len(on_indices):
                next_on_index = on_indices[on_cursor]
                duration = result[next_on_index]["time"] - off_time
                result[off_index]["duration"] = max(0.0, min(duration, MAX_DURATION))

    for event in result:
        if "duration" not in event:
            event["duration"] = 0.0
    return result


def load_tune(path: str | Path) -> Tune:
    """
    Load and validate one tune from its compact JSON representation.

    path : Path to a canonical JAMNet JSON tune.

    return : Validated Tune object.
    """
    source = Path(path)
    with source.open("r", encoding="utf-8") as stream:
        document = json.load(stream)
    if not isinstance(document, dict):
        raise SchemaError("tune JSON must contain a dictionary")

    missing = [key for key in ("name", "genre", "groove", "tracks") if key not in document]
    if missing:
        raise SchemaError(f"missing top-level fields: {', '.join(missing)}")
    if not isinstance(document["tracks"], list):
        raise SchemaError("tracks must be a list")

    tracks: list[Track] = []
    ignored_pitch_events = 0

    for track_index, raw_track in enumerate(document["tracks"]):
        if not isinstance(raw_track, dict):
            raise SchemaError(f"track {track_index} must be a dictionary")

        required = ("name", "part", "instrument", "volume", "events")
        missing_fields = [key for key in required if key not in raw_track]
        if missing_fields:
            raise SchemaError(
                f"track {track_index} missing fields: {', '.join(missing_fields)}"
            )
        if raw_track["part"] not in VALID_PARTS:
            raise SchemaError(f"unsupported track part: {raw_track['part']}")

        track_channel = raw_track.get("channel")
        if track_channel is not None:
            if (
                isinstance(track_channel, bool)
                or not isinstance(track_channel, int)
                or not 0 <= track_channel <= 15
            ):
                raise SchemaError("track channel must be an integer between 0 and 15")

        volume = raw_track["volume"]
        if isinstance(volume, bool) or not isinstance(volume, int) or not 0 <= volume <= 127:
            raise SchemaError("track volume must be an integer between 0 and 127")
        if not isinstance(raw_track["events"], list):
            raise SchemaError(f"track {track_index} events must be a list")

        events: list[Event] = []
        previous_time = float("-inf")
        for event_index, raw_event in enumerate(
            derive_durations(raw_track["events"], track_channel)
        ):
            if not isinstance(raw_event, dict):
                raise SchemaError(
                    f"track {track_index} event {event_index} must be a dictionary"
                )
            if "time" not in raw_event or "type" not in raw_event:
                raise SchemaError(
                    f"track {track_index} event {event_index} requires time and type"
                )

            time = require_number(
                raw_event["time"], f"track {track_index} event {event_index} time"
            )
            if time < 0:
                raise SchemaError("event time must be non-negative")
            if time < previous_time:
                raise SchemaError("events within a track must be chronological")
            previous_time = time

            event_type = raw_event["type"]
            if event_type not in VALID_JSON_TYPES:
                raise SchemaError(f"unsupported event type: {event_type}")

            pitch = raw_event.get("pitch")
            velocity = raw_event.get("velocity")
            duration = raw_event.get("duration")

            if event_type in ("on", "off"):
                if isinstance(pitch, bool) or not isinstance(pitch, int):
                    raise SchemaError("note pitch must be an integer")
                if pitch < MIN_PITCH or pitch > MAX_PITCH:
                    ignored_pitch_events += 1
                    continue
                if (
                    isinstance(velocity, bool)
                    or not isinstance(velocity, int)
                    or not 0 <= velocity <= 127
                ):
                    raise SchemaError("note velocity must be an integer between 0 and 127")
            else:
                pitch = None
                velocity = None

            if duration is not None:
                duration = require_number(duration, "event duration")
                if duration < 0 or duration > MAX_DURATION:
                    raise SchemaError(
                        f"event duration must be between 0 and {MAX_DURATION} seconds"
                    )

            events.append(
                Event(
                    time=time,
                    type=normalize_json_event_type(event_type),
                    pitch=pitch,
                    velocity=velocity,
                    duration=duration,
                    phrase=raw_event.get("phrase"),
                    chord=raw_event.get("chord"),
                    position=raw_event.get("position"),
                    bar=raw_event.get("bar"),
                    bpm=raw_event.get("bpm"),
                    signature=raw_event.get("signature"),
                    beat=raw_event.get("beat"),
                    variation=raw_event.get("variation"),
                    intensity=raw_event.get("intensity"),
                )
            )

        tracks.append(
            Track(
                name=str(raw_track["name"]),
                part=raw_track["part"],
                instrument=str(raw_track["instrument"]),
                volume=volume,
                events=tuple(events),
                channel=raw_track.get("channel"),
                playback=raw_track.get("playback"),
                record=raw_track.get("record"),
            )
        )

    return Tune(
        name=str(document["name"]),
        genre=str(document["genre"]),
        groove=str(document["groove"]),
        tracks=tuple(tracks),
        ignored_pitch_events=ignored_pitch_events,
    )
