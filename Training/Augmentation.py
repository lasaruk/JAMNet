"""Deterministic and randomized training data augmentation."""

from __future__ import annotations

from dataclasses import replace
import random

try:
    from .Constants import (
        MAX_SCALE_VARIATION,
        MAX_SPEED_VARIATION,
        PAUSE_PROBABILITY,
        MIN_PITCH,
        MAX_PITCH,
        MIN_BPM,
        MAX_BPM,
        MAX_DURATION,
    )
    from .Event import Event
    from .Track import Track
    from .Tune import Tune
except ImportError:
    from Constants import (
        MAX_SCALE_VARIATION,
        MAX_SPEED_VARIATION,
        PAUSE_PROBABILITY,
        MIN_PITCH,
        MAX_PITCH,
        MIN_BPM,
        MAX_BPM,
        MAX_DURATION,
    )
    from Event import Event
    from Track import Track
    from Tune import Tune


class Augmentation:
    def __init__(
        self,
        scale_variation: int = MAX_SCALE_VARIATION,
        speed_variation: float = MAX_SPEED_VARIATION,
        pause_probability: float = PAUSE_PROBABILITY,
        seed: int | None = None,
    ) -> None:
        """
        scale_variation : Maximum pitch shift in semitones.
        speed_variation : Maximum tempo shift in BPM.
        pause_probability : Independent probability of pausing each bar.
        seed : Optional deterministic random seed.
        """
        if scale_variation < 0:
            raise ValueError("scale_variation must not be negative")
        if speed_variation < 0:
            raise ValueError("speed_variation must not be negative")
        if pause_probability < 0 or pause_probability > 1:
            raise ValueError("pause_probability must be between 0 and 1")
        self.scale_variation = scale_variation
        self.speed_variation = speed_variation
        self.pause_probability = pause_probability
        self.random = random.Random(seed)

    def scale_tune(self, tune: Tune, semitones: int) -> Tune:
        """
        tune : Tune to transpose.
        semitones : Semitone offset to apply.

        return : Transposed tune with out-of-range notes removed.
        """
        tracks: list[Track] = []
        for track in tune.tracks:
            events: list[Event] = []
            for event in track.events:
                if event.pitch is None:
                    events.append(event)
                    continue
                pitch = event.pitch + semitones
                if pitch < MIN_PITCH or pitch > MAX_PITCH:
                    continue
                events.append(replace(event, pitch=pitch))
            tracks.append(replace(track, events=tuple(events)))
        return replace(tune, tracks=tuple(tracks))

    def speed_tune(self, tune: Tune, bpm_delta: float) -> Tune:
        """
        tune : Tune to rescale in time.
        bpm_delta : Tempo delta relative to the recorded BPM values.

        return : Time-scaled tune.
        """
        time_scale = 120.0 / (120.0 + bpm_delta)
        tracks: list[Track] = []
        for track in tune.tracks:
            events: list[Event] = []
            for event in track.events:
                if event.bpm is not None:
                    bpm = min(MAX_BPM, max(MIN_BPM, event.bpm + bpm_delta))
                else:
                    bpm = None
                duration = event.duration
                if duration is not None:
                    duration = min(MAX_DURATION, duration * time_scale)
                events.append(
                    replace(
                        event,
                        time=event.time * time_scale,
                        duration=duration,
                        bpm=bpm,
                    )
                )
            tracks.append(replace(track, events=tuple(events)))
        return replace(tune, tracks=tuple(tracks))

    def pause_human_part(self, tune: Tune) -> Tune:
        """
        tune : Tune whose human track shall receive random bar pauses.

        return : Tune with human note events removed in selected bars.
        """
        tracks: list[Track] = []
        for track in tune.tracks:
            if track.part != "human":
                tracks.append(track)
                continue

            bar_seconds = 2.0
            beat_events = [
                event for event in track.events
                if event.type == "BEAT" and event.bpm is not None
            ]
            if beat_events:
                bpm = beat_events[0].bpm
                bar_seconds = 4.0 * 60.0 / bpm

            paused_bars: set[int] = set()
            events: list[Event] = []
            for event in track.events:
                bar_index = int(event.time // bar_seconds)
                if bar_index not in paused_bars:
                    if self.random.random() < self.pause_probability:
                        paused_bars.add(bar_index)
                if bar_index in paused_bars:
                    if event.type in ("NOTE_ON", "NOTE_OFF"):
                        continue
                events.append(event)
            tracks.append(replace(track, events=tuple(events)))
        return replace(tune, tracks=tuple(tracks))

    def augment(self, tune: Tune) -> Tune:
        """
        tune : Tune to augment.

        return : Tune with random scale, tempo, and human pause augmentations.
        """
        semitones = self.random.randint(
            -self.scale_variation,
            self.scale_variation,
        )
        bpm_delta = self.random.uniform(
            -self.speed_variation,
            self.speed_variation,
        )
        tuned = self.scale_tune(tune, semitones)
        tuned = self.speed_tune(tuned, bpm_delta)
        return self.pause_human_part(tuned)
