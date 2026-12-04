"""Compatibility data-access layer backed by SQLite."""

import math

from database import SQLiteDataStore


class DataManager:

    def __init__(self, config):
        data_cfg = config.get("data", {})
        self.meta_columns = data_cfg.get("meta_columns", ["subject", "group"])
        self.pair_separator = data_cfg.get("pair_separator", "-")
        self.store = SQLiteDataStore(config)

    def get_subjects(self):
        return self.store.get_subjects()

    def get_subject_records(self):
        return self.store.get_subject_records()

    def get_recordings(self, subject):
        return self.store.get_recordings(subject)

    def get_subject_info(self, subject):
        return self.store.get_subject_info(subject)

    def get_connections(self, subject, metric, band):
        if metric == "Aperiodic":
            return {}
        selected_band = band.title() if band else "Broadband"
        values = self.store.get_values(subject, metric, selected_band)
        connections = {}
        for pair, value in values.items():
            parts = pair.split(self.pair_separator)
            if len(parts) != 2:
                continue
            connections[(parts[0], parts[1])] = value
        return connections

    def get_electrode_values(self, subject, metric):
        if metric != "Aperiodic":
            return {}
        return self.store.get_values(subject, metric, "Broadband")

    def get_metric_series(self, subject, metric, band, pairs):
        connections = self.get_connections(subject, metric, band)
        values = []
        for pair in pairs:
            parts = pair.split(self.pair_separator)
            if len(parts) != 2:
                values.append(None)
                continue
            a, b = parts
            values.append(connections.get((a, b), connections.get((b, a))))
        return values

    def get_electrode_series(self, subject, electrodes):
        values = self.get_electrode_values(subject, "Aperiodic")
        return [
            float(values[e]) if e in values and math.isfinite(values[e]) else None
            for e in electrodes
        ]
