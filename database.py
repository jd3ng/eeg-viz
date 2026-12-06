"""SQLite persistence and one-time import of the legacy Excel dataset."""

import logging
import math
import os
import re
import sqlite3
import threading
from contextlib import closing, contextmanager

import pandas as pd


DIAGNOSES = ("ASD", "SA", "Ep", "TD")
AVERAGE_PREFIX = "Average: "
AVERAGE_DEFINITIONS = (
    ("Average: Apraxia (SA)", "include", "SA"),
    ("Average: Non-Apraxia", "exclude", "SA"),
    ("Average: Seizure (Ep)", "include", "Ep"),
    ("Average: Non-Seizure", "exclude", "Ep"),
    ("Average: ASD", "include", "ASD"),
    ("Average: Typically Developing (TD)", "include", "TD"),
)
AVERAGE_LABELS = tuple(label for label, _, _ in AVERAGE_DEFINITIONS)
AVERAGE_GROUPS = {
    label.casefold(): (mode, diagnosis)
    for label, mode, diagnosis in AVERAGE_DEFINITIONS
}
LOGGER = logging.getLogger(__name__)


class SubjectConflictError(ValueError):
    """Raised when a subject name already belongs to another record."""


class SQLiteDataStore:

    def __init__(self, config):
        paths = config.get("paths", {})
        data_dir = paths.get("data_dir", ".")
        configured_path = os.path.abspath(
            paths.get(
                "database_file",
                os.path.join(data_dir, "eeg.sqlite3"),
            )
        )
        persistent_path = os.environ.get("EEGVIZ_DATABASE_FILE")
        self.path = (
            os.path.abspath(os.path.expanduser(persistent_path))
            if persistent_path
            else configured_path
        )
        self.legacy_paths = {
            "Coherence": paths.get("coherence_file"),
            "PLV": paths.get("plv_file"),
            "DAI": paths.get("dai_file"),
            "GC-DAI": paths.get("gcdai_file"),
            "Aperiodic": paths.get("aperiodic_file"),
            "subject_info": paths.get("subject_info_file"),
        }
        parent = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(parent, exist_ok=True)
        if (
            persistent_path
            and os.path.normcase(self.path) != os.path.normcase(configured_path)
            and not os.path.exists(self.path)
            and os.path.isfile(configured_path)
        ):
            with closing(sqlite3.connect(configured_path)) as source:
                with closing(sqlite3.connect(self.path)) as destination:
                    source.backup(destination)
            LOGGER.info(
                "Copied existing subject database from %s to %s",
                configured_path,
                self.path,
            )
        self._lock = threading.RLock()
        self._initialize()
        self._import_legacy_if_needed()
        self._remove_legacy_average_rows()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self):
        with self._lock, self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS subjects (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    age TEXT NOT NULL DEFAULT '',
                    gender TEXT NOT NULL DEFAULT '',
                    meds TEXT NOT NULL DEFAULT '',
                    other_dx TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    legacy_dx TEXT NOT NULL DEFAULT '',
                    legacy_group TEXT NOT NULL DEFAULT '',
                    is_average INTEGER NOT NULL DEFAULT 0
                        CHECK (is_average IN (0, 1))
                );

                CREATE TABLE IF NOT EXISTS diagnoses (
                    subject_id INTEGER NOT NULL
                        REFERENCES subjects(id) ON DELETE CASCADE,
                    diagnosis TEXT NOT NULL
                        CHECK (diagnosis IN ('ASD', 'SA', 'Ep', 'TD')),
                    PRIMARY KEY (subject_id, diagnosis)
                );

                CREATE TABLE IF NOT EXISTS recordings (
                    id INTEGER PRIMARY KEY,
                    subject_id INTEGER NOT NULL
                        REFERENCES subjects(id) ON DELETE CASCADE,
                    path TEXT NOT NULL,
                    original_name TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS metric_values (
                    subject_id INTEGER NOT NULL
                        REFERENCES subjects(id) ON DELETE CASCADE,
                    metric TEXT NOT NULL,
                    band TEXT NOT NULL,
                    feature TEXT NOT NULL,
                    value REAL NOT NULL,
                    PRIMARY KEY (subject_id, metric, band, feature)
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_metric_lookup
                    ON metric_values(metric, band, subject_id);
                CREATE INDEX IF NOT EXISTS idx_diagnosis_lookup
                    ON diagnoses(diagnosis, subject_id);
            """)

    @staticmethod
    def _clean_text(value):
        if value is None or pd.isna(value):
            return ""
        return str(value).strip()

    @staticmethod
    def _parse_legacy_diagnoses(value):
        text = SQLiteDataStore._clean_text(value)
        parts = [part.strip() for part in re.split(r"[,;]", text) if part.strip()]
        diagnoses = []
        other = []
        known = {item.casefold(): item for item in DIAGNOSES}
        for part in parts:
            diagnosis = known.get(part.casefold())
            if diagnosis and diagnosis not in diagnoses:
                diagnoses.append(diagnosis)
            elif part not in other:
                other.append(part)
        return diagnoses, ", ".join(other)

    @staticmethod
    def _is_average_name(name):
        lowered = str(name).strip().casefold()
        return lowered.startswith("average:") or lowered == "control_avg"

    def _import_legacy_if_needed(self):
        with self._lock, self._connect() as connection:
            imported = connection.execute(
                "SELECT value FROM settings WHERE key = 'legacy_imported'"
            ).fetchone()
            if imported:
                return
            missing = [
                (metric, path)
                for metric, path in self.legacy_paths.items()
                if path and not os.path.exists(path)
            ]
            required_missing = [
                (metric, path) for metric, path in missing
                if metric != "GC-DAI"
            ]
            if required_missing:
                raise FileNotFoundError(
                    "Cannot initialize SQLite because configured legacy data files are missing: "
                    + ", ".join(path for _, path in required_missing)
                )
            for metric, path in missing:
                LOGGER.warning(
                    "Skipping missing optional %s legacy data file: %s",
                    metric,
                    path,
                )

            info_rows = {}
            info_path = self.legacy_paths["subject_info"]
            if info_path and os.path.exists(info_path):
                info_frame = pd.read_excel(info_path)
                subject_column = next(
                    (column for column in info_frame.columns
                     if str(column).strip().casefold() == "subject"),
                    None
                )
                if subject_column:
                    for _, row in info_frame.iterrows():
                        name = self._clean_text(row.get(subject_column))
                        if not name:
                            continue
                        diagnosis_column = next(
                            (column for column in info_frame.columns
                             if str(column).strip().casefold() in ("dx", "dx.")),
                            None
                        )
                        diagnoses, other = self._parse_legacy_diagnoses(
                            row.get(diagnosis_column) if diagnosis_column else ""
                        )
                        comments_column = next(
                            (column for column in info_frame.columns
                             if str(column).strip().casefold() == "comments"),
                            None
                        )
                        info_rows[name.casefold()] = {
                            "name": name,
                            "age": self._clean_text(row.get("Age")),
                            "gender": self._clean_text(row.get("Gender")),
                            "meds": self._clean_text(row.get("Meds")),
                            "diagnoses": diagnoses,
                            "other_dx": other,
                            "notes": self._clean_text(
                                row.get(comments_column)
                                if comments_column else ""
                            ),
                            "legacy_dx": self._clean_text(
                                row.get(diagnosis_column)
                                if diagnosis_column else ""
                            ),
                        }

            legacy_books = []
            for metric, path in self.legacy_paths.items():
                if metric == "subject_info" or not path or not os.path.exists(path):
                    continue
                book = pd.read_excel(path, sheet_name=None)
                legacy_books.append((metric, book))

            subjects_by_name = {
                key: value["name"] for key, value in info_rows.items()
            }
            for _, book in legacy_books:
                for frame in book.values():
                    subject_column = next(
                        (column for column in frame.columns
                         if str(column).strip().casefold() == "subject"),
                        None
                    )
                    if subject_column is None:
                        continue
                    for _, row in frame.iterrows():
                        name = self._clean_text(row.get(subject_column))
                        if name:
                            subjects_by_name.setdefault(name.casefold(), name)

            connection.execute("BEGIN")
            for key, name in subjects_by_name.items():
                info = info_rows.get(key, {})
                connection.execute(
                    """INSERT OR IGNORE INTO subjects
                       (name, age, gender, meds, other_dx, notes, legacy_dx,
                        legacy_group, is_average)
                       VALUES (?, ?, ?, ?, ?, ?, ?, '', ?)""",
                    (
                        name,
                        info.get("age", ""),
                        info.get("gender", ""),
                        info.get("meds", ""),
                        info.get("other_dx", ""),
                        info.get("notes", ""),
                        info.get("legacy_dx", ""),
                        int(self._is_average_name(name)),
                    )
                )
                subject_row = connection.execute(
                    "SELECT id FROM subjects WHERE name = ?",
                    (name,)
                ).fetchone()
                for diagnosis in info.get("diagnoses", []):
                    connection.execute(
                        "INSERT OR IGNORE INTO diagnoses VALUES (?, ?)",
                        (subject_row["id"], diagnosis)
                    )

            for metric, book in legacy_books:
                for raw_band, frame in book.items():
                    if metric == "Aperiodic" and str(raw_band).casefold() != "alpha":
                        continue
                    band = "Broadband" if metric == "Aperiodic" else str(raw_band).title()
                    subject_column = next(
                        (column for column in frame.columns
                         if str(column).strip().casefold() == "subject"),
                        None
                    )
                    if subject_column is None:
                        continue
                    excluded = {
                        subject_column,
                        *[column for column in frame.columns
                          if str(column).strip().casefold() in ("group", "diagnosis")]
                    }
                    for _, row in frame.iterrows():
                        name = self._clean_text(row.get(subject_column))
                        if not name:
                            continue
                        subject_row = connection.execute(
                            "SELECT id FROM subjects WHERE name = ?",
                            (name,)
                        ).fetchone()
                        if subject_row is None:
                            continue
                        group_column = next(
                            (column for column in frame.columns
                             if str(column).strip().casefold() == "group"),
                            None
                        )
                        group = self._clean_text(
                            row.get(group_column) if group_column else ""
                        )
                        if group:
                            connection.execute(
                                "UPDATE subjects SET legacy_group = ? WHERE id = ?",
                                (group, subject_row["id"])
                            )
                        for feature in frame.columns:
                            if feature in excluded:
                                continue
                            try:
                                value = float(row[feature])
                            except (TypeError, ValueError):
                                continue
                            if not math.isfinite(value):
                                continue
                            connection.execute(
                                """INSERT OR REPLACE INTO metric_values
                                   (subject_id, metric, band, feature, value)
                                   VALUES (?, ?, ?, ?, ?)""",
                                (subject_row["id"], metric, band,
                                 str(feature), value)
                            )

            connection.execute(
                "INSERT INTO settings (key, value) VALUES ('legacy_imported', '1')"
            )

    def _remove_legacy_average_rows(self):
        setting = "standardized_averages_migrated"
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            migrated = connection.execute(
                "SELECT value FROM settings WHERE key = ?",
                (setting,),
            ).fetchone()
            if migrated:
                return
            connection.execute(
                """DELETE FROM subjects
                   WHERE is_average = 1
                      OR lower(trim(name)) = 'control_avg'
                      OR lower(trim(name)) LIKE 'average:%'"""
            )
            connection.execute(
                "INSERT INTO settings (key, value) VALUES (?, '1')",
                (setting,),
            )

    def get_subjects(self):
        with self._lock, self._connect() as connection:
            names = [
                row["name"] for row in connection.execute(
                    """SELECT name FROM subjects
                       WHERE is_average = 0
                         AND lower(trim(name)) <> 'control_avg'
                         AND lower(trim(name)) NOT LIKE 'average:%'
                       ORDER BY name COLLATE NOCASE"""
                )
            ]
        names.extend(AVERAGE_LABELS)
        return sorted(
            set(names),
            key=lambda name: (
                not name.casefold().startswith("average"),
                name.casefold(),
            ),
        )

    def get_subject_records(self):
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """SELECT id, name, age, gender, meds, other_dx, notes, legacy_dx
                   FROM subjects
                   WHERE is_average = 0
                     AND lower(trim(name)) <> 'control_avg'
                     AND lower(trim(name)) NOT LIKE 'average:%'
                   ORDER BY name COLLATE NOCASE"""
            ).fetchall()
            records = []
            for row in rows:
                diagnoses = [
                    item["diagnosis"] for item in connection.execute(
                        "SELECT diagnosis FROM diagnoses WHERE subject_id = ? ORDER BY diagnosis",
                        (row["id"],)
                    )
                ]
                records.append({
                    "subject": row["name"],
                    "dx": diagnoses,
                    "other_dx": row["other_dx"],
                    "age": row["age"],
                    "gender": row["gender"],
                    "meds": row["meds"],
                    "notes": row["notes"],
                    "legacy_dx": row["legacy_dx"],
                })
        return records

    def get_subject_info(self, subject):
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM subjects WHERE name = ? COLLATE NOCASE",
                (subject,)
            ).fetchone()
            if row is None:
                return {}
            diagnoses = [
                item["diagnosis"] for item in connection.execute(
                    "SELECT diagnosis FROM diagnoses WHERE subject_id = ? ORDER BY diagnosis",
                    (row["id"],)
                )
            ]
        if row["is_average"]:
            return {"Subject": row["name"], "Group": row["legacy_group"]}
        return {
            "Subject": row["name"],
            "Dx": diagnoses,
            "Other": row["other_dx"],
            "Age": row["age"],
            "Gender": row["gender"],
            "Meds": row["meds"],
            "Comments": row["notes"],
        }

    def get_recordings(self, subject):
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                """SELECT path, original_name FROM recordings
                   JOIN subjects ON subjects.id = recordings.subject_id
                   WHERE subjects.name = ? COLLATE NOCASE
                   ORDER BY recordings.id""",
                (subject,)
            ).fetchall()
        return [(row["path"], row["original_name"]) for row in rows]

    def get_values(self, subject, metric, band):
        average_group = (
            AVERAGE_GROUPS.get(subject.casefold())
            if subject else None
        )
        if (
            subject
            and average_group is None
            and (
                subject.casefold().startswith(AVERAGE_PREFIX.casefold())
                or subject.casefold() == "control_avg"
            )
        ):
            return {}

        with self._lock, self._connect() as connection:
            if average_group:
                membership, diagnosis = average_group
                if membership == "include":
                    rows = connection.execute(
                        """SELECT metric_values.feature,
                                  AVG(metric_values.value) AS value
                           FROM metric_values
                           JOIN diagnoses
                             ON diagnoses.subject_id = metric_values.subject_id
                           JOIN subjects
                             ON subjects.id = metric_values.subject_id
                           WHERE diagnoses.diagnosis = ?
                             AND subjects.is_average = 0
                             AND metric_values.metric = ?
                             AND metric_values.band = ?
                           GROUP BY metric_values.feature""",
                        (diagnosis, metric, band)
                    ).fetchall()
                else:
                    rows = connection.execute(
                        """SELECT metric_values.feature,
                                  AVG(metric_values.value) AS value
                           FROM metric_values
                           JOIN subjects
                             ON subjects.id = metric_values.subject_id
                           WHERE subjects.is_average = 0
                             AND NOT EXISTS (
                                 SELECT 1 FROM diagnoses
                                 WHERE diagnoses.subject_id = subjects.id
                                   AND diagnoses.diagnosis = ?
                             )
                             AND metric_values.metric = ?
                             AND metric_values.band = ?
                           GROUP BY metric_values.feature""",
                        (diagnosis, metric, band)
                    ).fetchall()
            else:
                rows = connection.execute(
                    """SELECT metric_values.feature, metric_values.value
                       FROM metric_values
                       JOIN subjects ON subjects.id = metric_values.subject_id
                       WHERE subjects.name = ? COLLATE NOCASE
                         AND metric_values.metric = ? AND metric_values.band = ?""",
                    (subject, metric, band)
                ).fetchall()

        return {row["feature"]: float(row["value"]) for row in rows}

    def _resolve_subject(self, connection, name):
        return connection.execute(
            "SELECT id FROM subjects WHERE name = ? COLLATE NOCASE",
            (name,)
        ).fetchone()

    @staticmethod
    def _insert_values(connection, subject_id, metric_values):
        for metric, bands in metric_values.items():
            for band, features in bands.items():
                for feature, raw_value in features.items():
                    if raw_value is None:
                        continue
                    value = float(raw_value)
                    if not math.isfinite(value):
                        continue
                    connection.execute(
                        """INSERT INTO metric_values
                           (subject_id, metric, band, feature, value)
                           VALUES (?, ?, ?, ?, ?)""",
                        (subject_id, metric, band, str(feature), value)
                    )

    def save_subject(self, old_name, info, metric_values, recordings,
                     replace=False):
        name = str(info.get("subject", "")).strip()
        if not name:
            raise ValueError("Subject name is required.")
        if len(name) > 120 or any(character in name for character in ("/", "\\", "\0")):
            raise ValueError("Subject name must be at most 120 characters and cannot contain path separators.")
        if self._is_average_name(name):
            raise ValueError("Average labels are reserved subject names.")
        raw_diagnoses = info.get("dx", [])
        if not isinstance(raw_diagnoses, (list, tuple, set)):
            raise ValueError("Diagnosis must be a list of selections.")
        diagnoses = list(dict.fromkeys(raw_diagnoses))
        invalid = [item for item in diagnoses if item not in DIAGNOSES]
        if invalid:
            raise ValueError("Unsupported diagnosis: " + ", ".join(invalid))
        old_paths = []
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = self._resolve_subject(connection, old_name) if old_name else None
            name_owner = self._resolve_subject(connection, name)
            if old_name and existing is None:
                raise KeyError("Subject no longer exists.")
            if name_owner and (not existing or name_owner["id"] != existing["id"]):
                raise SubjectConflictError(name)
            if existing and not replace:
                raise SubjectConflictError(name)
            if existing:
                existing_notes = connection.execute(
                    "SELECT notes FROM subjects WHERE id = ?",
                    (existing["id"],)
                ).fetchone()["notes"]
                old_paths = [
                    row["path"] for row in connection.execute(
                        "SELECT path FROM recordings WHERE subject_id = ?",
                        (existing["id"],)
                    )
                ]
                subject_id = existing["id"]
                connection.execute(
                    """UPDATE subjects SET name = ?, age = ?, gender = ?, meds = ?,
                       other_dx = ?, notes = ?, legacy_dx = '', legacy_group = '',
                       is_average = 0 WHERE id = ?""",
                    (
                        name,
                        str(info.get("age", "")).strip(),
                        str(info.get("gender", "")).strip(),
                        str(info.get("meds", "")).strip(),
                        str(info.get("other_dx", "")).strip(),
                        str(info.get("notes", existing_notes)).strip(),
                        subject_id,
                    )
                )
                connection.execute("DELETE FROM diagnoses WHERE subject_id = ?", (subject_id,))
                if metric_values is not None:
                    connection.execute("DELETE FROM metric_values WHERE subject_id = ?", (subject_id,))
                connection.execute("DELETE FROM recordings WHERE subject_id = ?", (subject_id,))
            else:
                cursor = connection.execute(
                    """INSERT INTO subjects (name, age, gender, meds, other_dx, notes)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        name,
                        str(info.get("age", "")).strip(),
                        str(info.get("gender", "")).strip(),
                        str(info.get("meds", "")).strip(),
                        str(info.get("other_dx", "")).strip(),
                        str(info.get("notes", "")).strip(),
                    )
                )
                subject_id = cursor.lastrowid

            for diagnosis in diagnoses:
                connection.execute(
                    "INSERT INTO diagnoses (subject_id, diagnosis) VALUES (?, ?)",
                    (subject_id, diagnosis)
                )
            if metric_values is not None:
                self._insert_values(connection, subject_id, metric_values)
            for path, original_name in recordings:
                connection.execute(
                    """INSERT INTO recordings (subject_id, path, original_name)
                       VALUES (?, ?, ?)""",
                    (subject_id, os.path.abspath(path), os.path.basename(original_name))
                )
        return old_paths

    def delete_subject(self, name):
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._resolve_subject(connection, name)
            if row is None:
                raise KeyError("Subject not found.")
            is_average = connection.execute(
                "SELECT is_average FROM subjects WHERE id = ?",
                (row["id"],)
            ).fetchone()["is_average"]
            if is_average:
                raise ValueError("Diagnosis averages cannot be deleted.")
            paths = [
                item["path"] for item in connection.execute(
                    "SELECT path FROM recordings WHERE subject_id = ?",
                    (row["id"],)
                )
            ]
            connection.execute("DELETE FROM subjects WHERE id = ?", (row["id"],))
        return paths
