import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from backend import EEGBackend
from database import AVERAGE_LABELS, SQLiteDataStore, SubjectConflictError
from data_manager import DataManager


class SQLiteDataStoreTests(unittest.TestCase):

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.data_directory = self.temporary_directory.name
        self.config = {
            "paths": {
                "data_dir": self.data_directory,
                "database_file": os.path.join(self.data_directory, "subjects.sqlite3"),
            }
        }

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_diagnosis_averages_follow_update_and_delete(self):
        store = SQLiteDataStore(self.config)
        metrics = {
            "Coherence": {"Alpha": {"F3-F4": 0.6}},
            "GC-DAI": {"Broadband": {"F3-F4": 0.25}},
        }
        store.save_subject(
            None,
            {"subject": "Case-1", "dx": ["ASD", "Ep"]},
            metrics,
            [],
        )
        self.assertEqual(
            store.get_values("Average: ASD", "Coherence", "Alpha"),
            {"F3-F4": 0.6},
        )
        self.assertEqual(
            store.get_values("Average: Seizure (Ep)", "GC-DAI", "Broadband"),
            {"F3-F4": 0.25},
        )

        store.save_subject(
            "Case-1",
            {"subject": "Case-1", "dx": ["TD"]},
            metrics,
            [],
            replace=True,
        )
        self.assertEqual(
            store.get_values("Average: ASD", "Coherence", "Alpha"),
            {},
        )
        self.assertEqual(
            store.get_values(
                "Average: Typically Developing (TD)", "Coherence", "Alpha"
            ),
            {"F3-F4": 0.6},
        )

        store.delete_subject("case-1")
        self.assertIn("Average: Typically Developing (TD)", store.get_subjects())
        self.assertEqual(
            store.get_values(
                "Average: Typically Developing (TD)", "Coherence", "Alpha"
            ),
            {},
        )

    def test_only_standard_average_groups_are_listed_and_computed(self):
        store = SQLiteDataStore(self.config)
        subjects = [
            ("Apraxia", ["SA"], 0.125),
            ("Seizure", ["Ep"], 0.375),
            ("Autism", ["ASD"], 0.625),
            ("Typically-Developing", ["TD"], 0.875),
            ("Unclassified", [], 1.125),
            ("Mixed", ["SA", "Ep"], 1.375),
        ]
        for name, diagnoses, value in subjects:
            store.save_subject(
                None,
                {"subject": name, "dx": diagnoses},
                {"Coherence": {"Alpha": {"F3-F4": value}}},
                [],
            )

        averages = {
            name for name in store.get_subjects()
            if name.casefold().startswith("average:")
        }
        self.assertEqual(averages, set(AVERAGE_LABELS))
        self.assertNotIn("CONTROL_AVG", store.get_subjects())
        self.assertEqual(
            store.get_values("Average: Apraxia (SA)", "Coherence", "Alpha"),
            {"F3-F4": 0.75},
        )
        self.assertEqual(
            store.get_values("Average: Non-Apraxia", "Coherence", "Alpha"),
            {"F3-F4": 0.75},
        )
        self.assertEqual(
            store.get_values("Average: Seizure (Ep)", "Coherence", "Alpha"),
            {"F3-F4": 0.875},
        )
        self.assertEqual(
            store.get_values("Average: Non-Seizure", "Coherence", "Alpha"),
            {"F3-F4": 0.6875},
        )
        self.assertEqual(
            store.get_values("Average: ASD", "Coherence", "Alpha"),
            {"F3-F4": 0.625},
        )
        self.assertEqual(
            store.get_values(
                "Average: Typically Developing (TD)", "Coherence", "Alpha"
            ),
            {"F3-F4": 0.875},
        )
        for obsolete in (
            "Average: SA",
            "Average: Ep",
            "Average: TD",
            "Average: Typically Developing",
            "CONTROL_AVG",
        ):
            self.assertEqual(
                store.get_values(obsolete, "Coherence", "Alpha"),
                {},
            )

    def test_duplicate_subject_names_are_case_insensitive(self):
        store = SQLiteDataStore(self.config)
        store.save_subject(
            None,
            {"subject": "Subject-A", "dx": ["SA"]},
            {},
            [],
        )
        with self.assertRaises(SubjectConflictError):
            store.save_subject(
                None,
                {"subject": "subject-a", "dx": ["TD"]},
                {},
                [],
            )

    def test_persistent_database_path_migrates_existing_data_and_survives_reopen(self):
        source_store = SQLiteDataStore(self.config)
        source_store.save_subject(
            None,
            {"subject": "Persisted-1", "dx": ["ASD"]},
            {"Coherence": {"Alpha": {"F3-F4": 0.6}}},
            [],
        )
        persistent_path = os.path.join(
            self.data_directory, "persistent", "eeg.sqlite3"
        )

        with patch.dict(os.environ, {"EEGVIZ_DATABASE_FILE": persistent_path}):
            migrated_store = SQLiteDataStore(self.config)
            self.assertEqual(
                migrated_store.get_values("Persisted-1", "Coherence", "Alpha"),
                {"F3-F4": 0.6},
            )
            migrated_store.save_subject(
                None,
                {"subject": "Persisted-2", "dx": ["TD"]},
                {"Coherence": {"Alpha": {"F3-F4": 0.8}}},
                [],
            )

            reopened_store = SQLiteDataStore(self.config)
            self.assertIn("Persisted-1", reopened_store.get_subjects())
            self.assertIn("Persisted-2", reopened_store.get_subjects())

    def test_info_only_update_preserves_metrics_without_recalculation(self):
        store = SQLiteDataStore(self.config)
        metrics = {"Coherence": {"Alpha": {"F3-F4": 0.6}}}
        store.save_subject(
            None,
            {"subject": "Case-1", "dx": ["ASD"]},
            metrics,
            [],
        )
        backend = EEGBackend(self.config, data=DataManager(self.config))
        backend.options = lambda: {}

        with patch("backend.compute_subject_metrics") as calculate_metrics:
            backend.update_subject(
                "Case-1",
                {"subject": "Case-1", "dx": ["TD"], "age": "12"},
            )

        calculate_metrics.assert_not_called()
        self.assertEqual(
            store.get_values("Case-1", "Coherence", "Alpha"),
            {"F3-F4": 0.6},
        )
        self.assertEqual(
            store.get_values("Average: ASD", "Coherence", "Alpha"),
            {},
        )
        self.assertEqual(
            store.get_values(
                "Average: Typically Developing (TD)", "Coherence", "Alpha"
            ),
            {"F3-F4": 0.6},
        )

    def test_precomputed_metrics_update_database_without_storing_edfs(self):
        store = SQLiteDataStore(self.config)
        backend = EEGBackend(self.config, data=DataManager(self.config))
        backend.options = lambda: {}
        first_metrics = {
            "Coherence": {"Alpha": {"F3-F4": 0.4}},
            "PLV": {"Alpha": {}},
            "DAI": {"Alpha": {}},
            "GC-DAI": {"Broadband": {"F3-F4": 0.2}},
            "Aperiodic": {"Broadband": {}},
        }

        backend.create_subject_from_metrics(
            {"subject": "Local-1", "dx": ["ASD"]},
            first_metrics,
        )

        self.assertEqual(store.get_recordings("Local-1"), [])
        self.assertEqual(
            store.get_values("Local-1", "Coherence", "Alpha"),
            {"F3-F4": 0.4},
        )
        self.assertEqual(
            store.get_values("Average: ASD", "Coherence", "Alpha"),
            {"F3-F4": 0.4},
        )

        backend.update_subject_from_metrics(
            "Local-1",
            {"subject": "Local-1", "dx": ["TD"]},
            {
                "Coherence": {"Alpha": {"F3-F4": 0.8}},
                "PLV": {"Alpha": {}},
                "DAI": {"Alpha": {}},
                "GC-DAI": {"Broadband": {}},
                "Aperiodic": {"Broadband": {}},
            },
        )
        self.assertEqual(
            store.get_values("Average: ASD", "Coherence", "Alpha"),
            {},
        )
        self.assertEqual(
            store.get_values(
                "Average: Typically Developing (TD)", "Coherence", "Alpha"
            ),
            {"F3-F4": 0.8},
        )
        self.assertEqual(store.get_recordings("Local-1"), [])

    def test_precomputed_metrics_reject_unknown_families_and_nonfinite_values(self):
        backend = EEGBackend(self.config, data=DataManager(self.config))
        with self.assertRaisesRegex(ValueError, "Unsupported metric"):
            backend.create_subject_from_metrics(
                {"subject": "Invalid-1", "dx": []},
                {"Unknown": {"Alpha": {"F3-F4": 0.4}}},
            )
        with self.assertRaisesRegex(ValueError, "must be finite"):
            backend.create_subject_from_metrics(
                {"subject": "Invalid-2", "dx": []},
                {
                    "Coherence": {"Alpha": {"F3-F4": float("inf")}},
                    "PLV": {"Alpha": {}},
                    "DAI": {"Alpha": {}},
                    "GC-DAI": {"Broadband": {}},
                    "Aperiodic": {"Broadband": {}},
                },
            )

    def test_import_migrates_metadata_and_metrics_without_exposing_aggregate_rows(self):
        info_path = os.path.join(self.data_directory, "patientinfo.xlsx")
        metrics_path = os.path.join(self.data_directory, "coherence.xlsx")
        pd.DataFrame([{
            "Subject": "Legacy-1",
            "Dx.": "ASD, Ep, Tics",
            "Age": 12,
            "Gender": "F",
            "Meds": "Medication",
            "Comments": "Preserve this note",
        }]).to_excel(info_path, index=False)
        with pd.ExcelWriter(metrics_path) as writer:
            pd.DataFrame([
                {"subject": "Legacy-1", "group": "ASD", "F3-F4": 0.4},
                {"subject": "Average: ASD", "group": "ASD", "F3-F4": 0.9},
                {"subject": "CONTROL_AVG", "group": "Control", "F3-F4": 0.8},
            ]).to_excel(writer, sheet_name="alpha", index=False)

        self.config["paths"].update({
            "subject_info_file": info_path,
            "coherence_file": metrics_path,
            "gcdai_file": os.path.join(self.data_directory, "gc_dai.xlsx"),
        })
        with self.assertLogs("database", level="WARNING") as captured:
            store = SQLiteDataStore(self.config)
        self.assertTrue(any("GC-DAI" in message for message in captured.output))
        self.assertEqual(
            store.get_values("Legacy-1", "Coherence", "Alpha"),
            {"F3-F4": 0.4},
        )
        record = store.get_subject_records()[0]
        self.assertEqual(record["dx"], ["ASD", "Ep"])
        self.assertEqual(record["other_dx"], "Tics")
        self.assertEqual(store.get_subject_info("Legacy-1")["Comments"], "Preserve this note")
        self.assertEqual(
            store.get_values("Average: ASD", "Coherence", "Alpha"),
            {"F3-F4": 0.4},
        )
        with store._connect() as connection:
            legacy_averages = connection.execute(
                """SELECT name FROM subjects
                   WHERE is_average = 1 OR lower(trim(name)) = 'control_avg'
                      OR lower(trim(name)) LIKE 'average:%'"""
            ).fetchall()
        self.assertEqual(legacy_averages, [])
        self.assertNotIn("CONTROL_AVG", store.get_subjects())


if __name__ == "__main__":
    unittest.main()
