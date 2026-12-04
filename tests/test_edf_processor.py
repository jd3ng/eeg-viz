import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from edf_processor import _process_recording, compute_subject_metrics


class EDFProcessorTests(unittest.TestCase):

    def test_multiple_recordings_are_averaged_per_feature(self):
        first = {
            "Coherence": {"Alpha": {"F3-F4": 0.2, "F3-F7": 0.4}},
            "GC-DAI": {"Broadband": {"F3-F4": -0.5}},
        }
        second = {
            "Coherence": {"Alpha": {"F3-F4": 0.8}},
            "GC-DAI": {"Broadband": {"F3-F4": 0.5}},
        }
        with tempfile.TemporaryDirectory() as directory:
            paths = [
                os.path.join(directory, "first.edf"),
                os.path.join(directory, "second.edf"),
            ]
            for path in paths:
                open(path, "wb").close()
            progress = []
            with patch("edf_processor._process_recording", side_effect=[first, second]):
                values = compute_subject_metrics(paths, progress.append)

        self.assertAlmostEqual(values["Coherence"]["Alpha"]["F3-F4"], 0.5)
        self.assertAlmostEqual(values["Coherence"]["Alpha"]["F3-F7"], 0.4)
        self.assertAlmostEqual(values["GC-DAI"]["Broadband"]["F3-F4"], 0.0)
        self.assertIn("Processing file 1 of 2: Complete", progress)
        self.assertIn("Processing file 2 of 2: Complete", progress)
        self.assertIn("Averaging metrics across 2 recordings", progress)

    def test_non_edf_uploads_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "not an EDF"):
            compute_subject_metrics(["recording.txt"])

    def test_pipeline_returns_all_metric_families_for_preprocessed_signals(self):
        sample_rate = 256
        time = np.arange(sample_rate * 16) / sample_rate
        random = np.random.default_rng(42)
        signals = np.vstack([
            np.sin(2 * np.pi * 10 * time) + 0.1 * random.normal(size=len(time)),
            np.sin(2 * np.pi * 10 * time - 0.4) + 0.1 * random.normal(size=len(time)),
            np.sin(2 * np.pi * 6 * time) + 0.1 * random.normal(size=len(time)),
        ])
        with patch(
            "edf_processor._load_preprocessed",
            return_value=(signals, sample_rate, ["FP1", "FP2", "F3"]),
        ):
            progress = []
            metrics = _process_recording("synthetic.edf", progress.append)

        self.assertEqual(
            set(metrics),
            {"Coherence", "PLV", "DAI", "GC-DAI", "Aperiodic"},
        )
        self.assertTrue(metrics["Coherence"]["Alpha"])
        self.assertTrue(metrics["PLV"]["Alpha"])
        self.assertTrue(metrics["DAI"]["Alpha"])
        self.assertTrue(metrics["GC-DAI"]["Broadband"])
        self.assertTrue(metrics["Aperiodic"]["Broadband"])
        self.assertIn("Loading and filtering EDF signals", progress)
        self.assertIn("Calculating PLV - Alpha band", progress)
        self.assertIn("Calculating GC-DAI residual models", progress)
        self.assertTrue(any("Calculating Aperiodic metrics" in item for item in progress))
        self.assertTrue(any("Calculating Coherence" in item for item in progress))
        self.assertTrue(any("Calculating DAI" in item for item in progress))


if __name__ == "__main__":
    unittest.main()
