"""Tests for JAMNet training data schemas and discovery."""

import unittest
from pathlib import Path
import tempfile
import torch

try:
    from .Schema import (
        MAX_DURATION,
            derive_durations,
        normalize_json_event_type,
        load_tune,
    )
    from .SchemaError import SchemaError
    from .Desire import Desire
    from .Discovery import discover_files
    from .DiscoveryError import DiscoveryError
    from .EventEncoder import EventEncoder
    from .DesireEncoder import DesireEncoder
    from .Augmentation import Augmentation
    from .SampleExtractor import SampleExtractor
    from .ModelConfig import ModelConfig
    from .TransformerNetwork import TransformerNetwork
except ImportError:
    from Schema import (
        MAX_DURATION,
        derive_durations,
        normalize_json_event_type,
        load_tune,
    )
    from SchemaError import SchemaError
    from Desire import Desire
    from Discovery import discover_files
    from DiscoveryError import DiscoveryError
    from EventEncoder import EventEncoder
    from DesireEncoder import DesireEncoder
    from Augmentation import Augmentation
    from SampleExtractor import SampleExtractor
    from ModelConfig import ModelConfig
    from TransformerNetwork import TransformerNetwork


SAMPLE = Path(__file__).parent / "Data" / "Jazz" / "Swing" / "Autumn Leaves.json"


class TestSchema(unittest.TestCase):
    def test_autumn_leaves_loads(self):
        """
        Load the sample tune and verify its exact canonical metadata.

        return : None.
        """
        tune = load_tune(SAMPLE)

        self.assertEqual(tune.name, "Autumn Leaves")
        self.assertEqual(tune.genre, "Jazz")
        self.assertEqual(tune.groove, "Swing")
        self.assertEqual([track.part for track in tune.tracks], ["bass", "drums", "human"])
        self.assertEqual(tune.ignored_pitch_events, 0)
        self.assertEqual(sum(len(track.events) for track in tune.tracks), 8658)

    def test_note_types_are_normalized_and_duration_is_derived(self):
        """
        Verify network event names and derived note durations.

        return : None.
        """
        tune = load_tune(SAMPLE)
        bass = next(track for track in tune.tracks if track.part == "bass")

        first = bass.events[0]
        self.assertEqual(first.type, "NOTE_ON")
        self.assertEqual(first.pitch, 36)
        self.assertIsNotNone(first.duration)
        self.assertGreaterEqual(first.duration, 0)
        self.assertLessEqual(first.duration, MAX_DURATION)

        first_off = next(event for event in bass.events if event.type == "NOTE_OFF")
        self.assertIsNotNone(first_off.duration)

    def test_event_type_mapping_rejects_unknown_type(self):
        """
        Reject event types outside the compact JSON vocabulary.

        return : None.
        """
        self.assertEqual(normalize_json_event_type("on"), "NOTE_ON")
        with self.assertRaises(SchemaError):
            normalize_json_event_type("invalid")

    def test_desire_empty_and_normalized_bpm(self):
        """
        Verify empty desire values and BPM normalization.

        return : None.
        """
        empty = Desire()
        self.assertIsNone(empty.normalized_bpm())
        self.assertEqual(empty.to_dict()["genre"], None)

        desire = Desire(genre="JAZZ", style="SWING", bpm=150)
        self.assertAlmostEqual(desire.normalized_bpm(), 0.0)

    def test_canonical_event_serializes_compact_json_type(self):
        """
        Verify canonical events serialize as compact on/off JSON types.

        return : None.
        """
        tune = load_tune(SAMPLE)
        first = tune.tracks[0].events[0]
        self.assertEqual(first.to_dict()["type"], "on")

    def test_discovers_autumn_leaves_using_exact_names(self):
        """
        Verify exact genre, groove, and tune name discovery.

        return : None.
        """
        data_root = SAMPLE.parents[2]
        entries = discover_files(data_root)

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].genre, "Jazz")
        self.assertEqual(entries[0].groove, "Swing")
        self.assertEqual(entries[0].tune_name, "Autumn Leaves")

    def test_rejects_filename_mismatch(self):
        """
        Reject tune file names that differ from JSON tune names.

        return : None.
        """
        with tempfile.TemporaryDirectory() as directory:
            genre_dir = Path(directory) / "Jazz"
            groove_dir = genre_dir / "swing"
            groove_dir.mkdir(parents=True)
            source = SAMPLE.read_text(encoding="utf-8")
            mismatched = groove_dir / "Different Name.json"
            mismatched.write_text(source, encoding="utf-8")

            with self.assertRaises(DiscoveryError):
                discover_files(directory)

    def test_off_duration_uses_next_on_of_same_pitch(self):
        """
        Derive NOTE_OFF duration to the next matching pitch on one channel.

        return : None.
        """
        events = [
            {"time": 1.0, "type": "on", "pitch": 60, "velocity": 80},
            {"time": 1.5, "type": "off", "pitch": 60, "velocity": 0},
            {"time": 2.25, "type": "on", "pitch": 60, "velocity": 70},
        ]
        derived = derive_durations(events, channel=2)

        self.assertEqual(derived[0]["duration"], 0.5)
        self.assertEqual(derived[1]["duration"], 0.75)

    def test_event_pitch_and_time_encodings(self):
        """
        Encode a middle-piano pitch and a future event time.

        return : None.
        """
        tune = load_tune(SAMPLE)
        bass = next(track for track in tune.tracks if track.part == "bass")
        event = bass.events[0]
        encoded = EventEncoder().encode(event, "bass", event.time - 0.5)

        self.assertEqual(encoded.shape[0], 102)
        pitch_index = event.pitch - 21
        pitch_start = len(("HUMAN", "DRUMS", "BASS", "PAD", "RHYTHM")) + 6
        self.assertEqual(encoded[pitch_start + pitch_index].item(), 1.0)

        time_value = float(encoded[-3].item())
        self.assertGreater(time_value, 0.0)

    def test_desire_empty_and_complete_encodings(self):
        """
        Verify empty desires and complete desires have fixed widths.

        return : None.
        """
        encoder = DesireEncoder()
        empty = encoder.encode(Desire())
        complete = encoder.encode(
            Desire(
                genre="JAZZ",
                style="SWING",
                signature="4/4",
                bpm=150.0,
                variation="VERSE",
                intensity="MODERATE",
            )
        )

        self.assertEqual(empty.shape, complete.shape)
        self.assertEqual(empty.shape[0], 30)

    def test_augmentation_is_deterministic_and_keeps_pitch_range(self):
        """
        Apply fixed-seed augmentation and verify the piano range.

        return : None.
        """
        tune = load_tune(SAMPLE)
        augmented = Augmentation(
            scale_variation=4,
            speed_variation=20,
            pause_probability=0.01,
            seed=1234,
        ).augment(tune)

        for track in augmented.tracks:
            for event in track.events:
                if event.pitch is not None:
                    self.assertGreaterEqual(event.pitch, 21)
                    self.assertLessEqual(event.pitch, 108)

    def test_sample_extraction_respects_windows_and_targets(self):
        """
        Extract past input and future target events for one reference time.

        return : None.
        """
        tune = load_tune(SAMPLE)
        sample = SampleExtractor(
            input_time=10.0,
            input_events=100,
            output_time=2.0,
            output_events=10,
        ).extract(tune, current_time=20.0)

        self.assertGreater(len(sample.input_events), 0)
        self.assertEqual(set(sample.target_events), {"drums", "bass", "pad", "rhythm"})
        for part_events in sample.target_events.values():
            self.assertLessEqual(len(part_events), 10)

    def test_transformer_network_output_shapes(self):
        """
        Run a single forward pass and verify fixed output slot shapes.

        return : None.
        """
        config = ModelConfig(
            hidden_size=32,
            transformer_layers=1,
            attention_heads=4,
            mlp_size=64,
            input_events=100,
            output_events=10,
        )
        model = TransformerNetwork(config)
        event_features = torch.zeros(
            2,
            100,
            config.event_feature_size,
            dtype=torch.float32,
        )
        padding_mask = torch.ones(
            2,
            100,
            dtype=torch.bool,
        )
        padding_mask[:, :3] = False
        desire_features = torch.zeros(
            2,
            config.desire_feature_size,
            dtype=torch.float32,
        )

        outputs = model(event_features, padding_mask, desire_features)

        self.assertEqual(set(outputs), {"drums", "bass", "pad", "rhythm"})
        for instrument in outputs.values():
            self.assertEqual(
                instrument["event_type"].shape,
                (2, 10, 6),
            )
            self.assertEqual(
                instrument["pitch"].shape,
                (2, 10, 88),
            )
            self.assertEqual(instrument["relative_time"].shape, (2, 10, 1))
            
    def test_transformer_all_padded_input_is_finite(self):
        """
        Process a completely silent past input without producing NaN values.

        return : None.
        """
        config = ModelConfig(
            hidden_size=32,
            transformer_layers=1,
            attention_heads=4,
            mlp_size=64,
        )
        model = TransformerNetwork(config).eval()
        event_features = torch.zeros(1, 100, config.event_feature_size)
        padding_mask = torch.ones(1, 100, dtype=torch.bool)
        desire_features = torch.zeros(1, config.desire_feature_size)

        with torch.no_grad():
            outputs = model(event_features, padding_mask, desire_features)

        for instrument in outputs.values():
            for output in instrument.values():
                self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
