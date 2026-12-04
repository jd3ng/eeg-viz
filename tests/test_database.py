import os
import tempfile
import unittest

import pandas as pd

from database import SQLiteDataStore, SubjectConflictError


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
            store.get_values("Average: Ep", "GC-DAI", "Broadband"),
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
            store.get_values("Average: TD", "Coherence", "Alpha"),
            {"F3-F4": 0.6},
        )

        store.delete_subject("case-1")
        self.assertNotIn("Average: TD", store.get_subjects())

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


if __name__ == "__main__":
    unittest.main()
