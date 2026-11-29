"""Extract fixed input and target windows from augmented tunes."""

from __future__ import annotations

from dataclasses import replace

try:
    from .Constants import (
        MAX_INPUT_EVENTS,
        MAX_INPUT_TIME,
        MAX_OUTPUT_EVENTS,
        MAX_OUTPUT_TIME,
    )
    from .Event import Event
    from .Sample import Sample
    from .Tune import Tune
except ImportError:
    from Constants import (
        MAX_INPUT_EVENTS,
        MAX_INPUT_TIME,
        MAX_OUTPUT_EVENTS,
        MAX_OUTPUT_TIME,
    )
    from Event import Event
    from Sample import Sample
    from Tune import Tune


class SampleExtractor:
    def __init__(
        self,
        input_time: float = MAX_INPUT_TIME,
        input_events: int = MAX_INPUT_EVENTS,
        output_time: float = MAX_OUTPUT_TIME,
        output_events: int = MAX_OUTPUT_EVENTS,
    ) -> None:
        """
        input_time : Maximum seconds of past input.
        input_events : Maximum past event count.
        output_time : Maximum seconds of future target.
        output_events : Maximum target events per instrument.
        """
        if input_time < 0 or output_time < 0:
            raise ValueError("input and output horizons must not be negative")
        if input_events < 0 or output_events < 0:
            raise ValueError("event limits must not be negative")
        self.input_time = input_time
        self.input_events = input_events
        self.output_time = output_time
        self.output_events = output_events

    def extract(
        self,
        tune: Tune,
        current_time: float,
        scale_semitones: int = 0,
        bpm_delta: float = 0.0,
    ) -> Sample:
        """
        tune : Augmented tune containing canonical events.
        current_time : Global reference time.
        scale_semitones : Applied pitch scale variation.
        bpm_delta : Applied tempo variation.

        return : Fixed-window training sample.
        """
        input_events: list[tuple[str, Event]] = []
        targets = {
            "drums": [],
            "bass": [],
            "pad": [],
            "rhythm": [],
        }

        past_start = current_time - self.input_time
        future_end = current_time + self.output_time

        for track in tune.tracks:
            for event in track.events:
                if past_start <= event.time <= current_time:
                    input_events.append((track.part.upper(), event))
                if (
                    track.part in targets
                    and current_time < event.time <= future_end
                ):
                    targets[track.part].append(event)

        input_events.sort(key=lambda item: item[1].time)
        if len(input_events) > self.input_events:
            input_events = input_events[-self.input_events:]

        target_events: dict[str, tuple[Event, ...]] = {}
        for part, events in targets.items():
            events.sort(key=lambda event: event.time)
            target_events[part] = tuple(events[:self.output_events])

        return Sample(
            current_time=current_time,
            scale_semitones=scale_semitones,
            bpm_delta=bpm_delta,
            input_events=tuple(input_events),
            target_events=target_events,
        )
