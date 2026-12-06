"""Web-ready backend API for the EEG visualization.

This module has NO PyQt dependency. Every method returns plain,
JSON-serializable Python objects (dicts / lists / numbers / strings),
so it can sit behind any web framework (stdlib http.server, Flask,
FastAPI, ...) and feed a browser front-end.

The desktop PyQt GUI talks to DataManager directly; the browser
front-end talks to this class. Both share the same core
(DataManager + colors), so the two front-ends stay consistent.

Typical usage from a web handler:

    backend = EEGBackend(load_config())
    payload = backend.compare("AA", "AG", "Coherence", "Alpha")
    return json.dumps(payload)
"""

from data_manager import DataManager
from colors import value_to_hex, difference_to_hex
from database import DIAGNOSES, SubjectConflictError
from edf_processor import compute_subject_metrics
import math
import os
import shutil
import uuid


class EEGBackend:

    def __init__(self, config, data=None):
        self.config = config
        # Reuse an existing DataManager (e.g. the desktop GUI's) when given,
        # so the workbooks are only loaded once.
        self.data = data if data is not None else DataManager(config)

    # ------------------------------------------------------------------
    # Catalog / dropdown options
    # ------------------------------------------------------------------

    def subjects(self):
        """List of patient/subject ids available for selection."""
        return self.data.get_subjects()

    def metrics(self):
        return self.config.get("metrics", {}).get("options", ["Coherence", "PLV", "DAI", "GC-DAI", "Aperiodic"])

    def bands(self):
        return self.config.get("bands", {}).get(
            "options", ["Alpha", "Beta", "Delta", "Theta", "Gamma"]
        )

    def defaults(self):
        return {
            "metric": self.config.get("metrics", {}).get("default"),
            "band": self.config.get("bands", {}).get("default"),
        }

    def options(self):
        """Everything a front-end needs to build its selectors at once."""
        return {
            "subjects": self.subjects(),
            "subject_records": self.data.get_subject_records(),
            "diagnoses": ["ASD", "SA", "Ep", "TD"],
            "metrics": self.metrics(),
            "bands": self.bands(),
            "bands_by_metric": {
                "GC-DAI": ["Broadband"] + self.bands(),
                "Aperiodic": ["Broadband"],
            },
            "defaults": self.defaults(),
            "coherence_plot": self.coherence_plot_config()
        }

    def _recordings_directory(self):
        paths = self.config.get("paths", {})
        data_dir = paths.get("data_dir", ".")
        directory = paths.get("upload_dir", os.path.join(data_dir, "raw_uploads"))
        os.makedirs(directory, exist_ok=True)
        return directory

    @staticmethod
    def _validate_subject_info(info):
        name = str(info.get("subject", "")).strip()
        if not name:
            raise ValueError("Subject name is required.")
        if len(name) > 120 or any(character in name for character in ("/", "\\", "\0")):
            raise ValueError("Subject name must be at most 120 characters and cannot contain path separators.")
        if name.casefold().startswith("average:") or name.casefold() == "control_avg":
            raise ValueError("Average labels are reserved subject names.")
        diagnoses = info.get("dx", [])
        if not isinstance(diagnoses, (list, tuple, set)):
            raise ValueError("Diagnosis must be a list of selections.")
        invalid = [item for item in diagnoses if item not in DIAGNOSES]
        if invalid:
            raise ValueError("Unsupported diagnosis: " + ", ".join(invalid))
        return name

    def _copy_recordings(self, source_paths, display_names):
        if not source_paths or len(source_paths) != len(display_names):
            raise ValueError("Provide a filename for each EDF recording.")
        directory = os.path.join(self._recordings_directory(), uuid.uuid4().hex)
        os.makedirs(directory)
        stored = []
        try:
            for index, (source, display_name) in enumerate(
                zip(source_paths, display_names), start=1
            ):
                if os.path.splitext(display_name)[1].casefold() != ".edf":
                    raise ValueError(f"{display_name} is not an EDF file.")
                destination = os.path.join(directory, f"{index:03d}_{uuid.uuid4().hex}.edf")
                shutil.copyfile(source, destination)
                stored.append((destination, display_name))
            return stored
        except Exception:
            shutil.rmtree(directory)
            raise

    @staticmethod
    def _remove_recordings(paths, storage_directory=None):
        storage_directory = os.path.realpath(storage_directory) if storage_directory else None
        for path in paths:
            resolved = os.path.realpath(path)
            if storage_directory:
                try:
                    if os.path.commonpath((storage_directory, resolved)) != storage_directory:
                        raise ValueError("Refusing to remove a recording outside the upload directory.")
                except ValueError:
                    raise
            try:
                os.remove(resolved)
            except FileNotFoundError:
                continue
            parent = os.path.dirname(resolved)
            try:
                os.rmdir(parent)
            except OSError:
                pass

    def create_subject(
        self, info, edf_paths, display_names, replace=False,
        progress_callback=None
    ):
        name = self._validate_subject_info(info)
        editable_names = {
            record["subject"].casefold()
            for record in self.data.get_subject_records()
        }
        subject_names = {item.casefold() for item in self.subjects()}
        if name.casefold() in subject_names and name.casefold() not in editable_names:
            raise ValueError("Diagnosis averages and imported aggregate rows are reserved names.")
        if name.casefold() in editable_names and not replace:
            raise SubjectConflictError(name)
        metrics = compute_subject_metrics(edf_paths, progress_callback)
        if progress_callback is not None:
            progress_callback("Copying uploaded EDF files")
        recordings = self._copy_recordings(edf_paths, display_names)
        try:
            if progress_callback is not None:
                progress_callback("Saving subject data and updating diagnosis averages")
            old_paths = self.data.store.save_subject(
                name if replace else None,
                info,
                metrics,
                recordings,
                replace=replace,
            )
        except Exception:
            self._remove_recordings(
                [path for path, _ in recordings], self._recordings_directory()
            )
            raise
        self._remove_recordings(old_paths, self._recordings_directory())
        if progress_callback is not None:
            progress_callback("Refreshing dataset")
        return self.options()

    def _validate_computed_metrics(self, metrics):
        if not isinstance(metrics, dict) or not metrics:
            raise ValueError("Computed metrics are required.")

        supported_metrics = set(self.metrics())
        supported_bands = set(self.bands())
        sanitized = {}
        value_count = 0
        feature_count = 0
        for metric, bands in metrics.items():
            if metric not in supported_metrics:
                raise ValueError(f"Unsupported metric: {metric}")
            if not isinstance(bands, dict):
                raise ValueError(f"Invalid band data for {metric}.")
            sanitized[metric] = {}
            for band, features in bands.items():
                allowed_bands = (
                    {"Broadband"}
                    if metric in {"GC-DAI", "Aperiodic"}
                    else supported_bands
                )
                if band not in allowed_bands:
                    raise ValueError(f"Unsupported band for {metric}: {band}")
                if not isinstance(features, dict):
                    raise ValueError(f"Invalid feature data for {metric}/{band}.")
                sanitized[metric][band] = {}
                for feature, raw_value in features.items():
                    feature_count += 1
                    if feature_count > 25000:
                        raise ValueError("Computed metrics contain too many features.")
                    if not isinstance(feature, str) or not feature or len(feature) > 120:
                        raise ValueError("Metric feature names must be non-empty strings up to 120 characters.")
                    if raw_value is None:
                        sanitized[metric][band][feature] = None
                        continue
                    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                        raise ValueError(f"Metric value for {feature} must be numeric.")
                    value = float(raw_value)
                    if not math.isfinite(value):
                        raise ValueError(f"Metric value for {feature} must be finite.")
                    sanitized[metric][band][feature] = value
                    value_count += 1
        missing_metrics = supported_metrics - set(metrics)
        if missing_metrics:
            raise ValueError(
                "Missing metric families: " + ", ".join(sorted(missing_metrics))
            )
        if value_count == 0:
            raise ValueError("Computed metrics contain no numeric values.")
        return sanitized

    def create_subject_from_metrics(
        self, info, metrics, replace=False, progress_callback=None
    ):
        name = self._validate_subject_info(info)
        editable_names = {
            record["subject"].casefold()
            for record in self.data.get_subject_records()
        }
        subject_names = {item.casefold() for item in self.subjects()}
        if name.casefold() in subject_names and name.casefold() not in editable_names:
            raise ValueError("Diagnosis averages and imported aggregate rows are reserved names.")
        if name.casefold() in editable_names and not replace:
            raise SubjectConflictError(name)
        metric_values = self._validate_computed_metrics(metrics)
        if progress_callback is not None:
            progress_callback("Saving locally computed metrics and updating diagnosis averages")
        old_paths = self.data.store.save_subject(
            name if replace else None,
            info,
            metric_values,
            [],
            replace=replace,
        )
        self._remove_recordings(old_paths, self._recordings_directory())
        if progress_callback is not None:
            progress_callback("Refreshing dataset")
        return self.options()

    def update_subject_from_metrics(
        self, old_name, info, metrics, progress_callback=None
    ):
        editable_names = {
            record["subject"].casefold()
            for record in self.data.get_subject_records()
        }
        if old_name.casefold() not in editable_names:
            raise KeyError("Subject not found.")
        name = self._validate_subject_info(info)
        if name.casefold() != old_name.casefold():
            all_names = {item.casefold() for item in self.subjects()}
            if name.casefold() in all_names:
                raise SubjectConflictError(name)
        metric_values = self._validate_computed_metrics(metrics)
        if progress_callback is not None:
            progress_callback("Saving locally computed metrics and updating diagnosis averages")
        old_paths = self.data.store.save_subject(
            old_name, info, metric_values, [], replace=True
        )
        self._remove_recordings(old_paths, self._recordings_directory())
        if progress_callback is not None:
            progress_callback("Refreshing dataset")
        return self.options()

    def update_subject(
        self, old_name, info, edf_paths=None, display_names=None,
        progress_callback=None
    ):
        editable_names = {
            record["subject"].casefold()
            for record in self.data.get_subject_records()
        }
        if old_name.casefold() not in editable_names:
            raise KeyError("Subject not found.")
        name = self._validate_subject_info(info)
        if name.casefold() != old_name.casefold():
            all_names = {item.casefold() for item in self.subjects()}
            if name.casefold() in all_names:
                raise SubjectConflictError(name)
        stored_recordings = self.data.get_recordings(old_name)
        sources = list(edf_paths or [path for path, _ in stored_recordings])
        names = list(display_names or [name for _, name in stored_recordings])
        if len(sources) != len(names):
            raise ValueError("Each uploaded EDF must have a filename.")
        if edf_paths:
            metrics = compute_subject_metrics(sources, progress_callback)
            if progress_callback is not None:
                progress_callback("Copying uploaded EDF files")
            recordings = self._copy_recordings(sources, names)
        else:
            metrics = None
            recordings = stored_recordings
        try:
            if progress_callback is not None:
                progress_callback(
                    "Saving subject information and updating diagnosis averages"
                )
            old_paths = self.data.store.save_subject(
                old_name, info, metrics, recordings, replace=True
            )
        except Exception:
            if edf_paths:
                self._remove_recordings(
                    [path for path, _ in recordings], self._recordings_directory()
                )
            raise
        if edf_paths:
            self._remove_recordings(old_paths, self._recordings_directory())
        if progress_callback is not None:
            progress_callback("Refreshing dataset")
        return self.options()

    def delete_subject(self, name):
        paths = self.data.store.delete_subject(name)
        self._remove_recordings(paths, self._recordings_directory())
        return self.options()

    # ------------------------------------------------------------------
    # Head geometry / layout (static; depends only on config)
    # ------------------------------------------------------------------

    def head_layout(self):
        """Electrode positions, lobe groups, and head outline geometry."""
        appearance = self.config["appearance"]
        head = appearance["head"]

        # Map each electrode to its lobe so the front-end can color it.
        electrode_lobe = {}
        lobes = {}
        for lobe, cfg in self.config["lobes"].items():
            lobes[lobe] = {
                "color": cfg["color"],
                "electrodes": list(cfg["electrodes"]),
                "visible": cfg.get("visible", True),
            }
            for electrode in cfg["electrodes"]:
                electrode_lobe[electrode] = lobe

        electrodes = []
        for name, (x, y) in self.config["electrode_positions"].items():
            lobe = electrode_lobe.get(name)
            electrodes.append({
                "name": name,
                "x": x,
                "y": y,
                "lobe": lobe,
                "color": lobes.get(lobe, {}).get("color", "#FFFFFF"),
            })

        return {
            "radius": head["radius"],
            "background": appearance.get("background", "#000000"),
            "electrode_diameter": appearance.get("electrode", {}).get("diameter", 25),
            "connection_curvature": appearance.get("connection", {}).get("curvature", 0.25),
            "nose": {
                "width": head.get("nose_width", 60),
                "height": head.get("nose_height", 45),
            },
            "ear_radius": head.get("ear_radius", 28),
            "lobes": lobes,
            "electrodes": electrodes,
        }

    # ------------------------------------------------------------------
    # Connectivity data
    # ------------------------------------------------------------------

    def connectivity(self, subject, metric, band):
        """Connections for a single patient, with precomputed colors."""
        raw = self.data.get_connections(subject, metric, band)

        connections = [
            {
                "source": a,
                "target": b,
                "value": value,
                "color": value_to_hex(value, metric),
            }
            for (a, b), value in raw.items()
        ]

        return {
            "subject": subject,
            "metric": metric,
            "band": band,
            "connections": connections,
        }
        
    def electrode_values(self, subject, metric):
        """Single-electrode metrics such as aperiodic exponent."""

        raw = self.data.get_electrode_values(subject, metric)

        values = {
            electrode: {
                "value": value,
                "color": value_to_hex(value, metric)
            }
            for electrode, value in raw.items()
        }

        return {
            "subject": subject,
            "metric": metric,
            "values": values
        }

    def compare(self, subject_a, subject_b, metric, band):

        if metric == "Aperiodic":
            return {
                "metric": metric,
                "left": {
                    **self.electrode_values(subject_a, metric),
                    "info": self.data.get_subject_info(subject_a)
                },
                "right": {
                    **self.electrode_values(subject_b, metric),
                    "info": self.data.get_subject_info(subject_b)
                }
            }

        return {
            "metric": metric,
            "band": band,
            "left": {
                **self.connectivity(subject_a, metric, band),
                "info": self.data.get_subject_info(subject_a)
            },

            "right": {
                **self.connectivity(subject_b, metric, band),
                "info": self.data.get_subject_info(subject_b)
            }
        }
        
    def difference(self, subject_a, subject_b, metric, band):
        
        if metric == "Aperiodic":

            raw_a = self.data.get_electrode_values(subject_a, metric)
            raw_b = self.data.get_electrode_values(subject_b, metric)

            electrodes = set(raw_a.keys()) | set(raw_b.keys())

            diffs = {
                e: raw_b.get(e, 0) - raw_a.get(e, 0)
                for e in electrodes
            }

            max_diff = max(abs(v) for v in diffs.values()) if diffs else 1

            values = {
                e: {
                    "value": diff,
                    "color": difference_to_hex(diff, max_diff)
                }
                for e, diff in diffs.items()
            }

            return {
                "mode": "difference",
                "metric": metric,
                "subject_a": subject_a,
                "subject_b": subject_b,
                "values": values
            }
        
        raw_a = self.data.get_connections(subject_a, metric, band)
        raw_b = self.data.get_connections(subject_b, metric, band)

        pairs = set(raw_a.keys()) | set(raw_b.keys())

        diffs = {
            pair: raw_b.get(pair, 0) - raw_a.get(pair, 0)
            for pair in pairs
        }

        max_diff = max(abs(v) for v in diffs.values()) if diffs else 1

        connections = []

        for (a, b), diff in diffs.items():
            connections.append({
                "source": a,
                "target": b,
                "value": diff,
                "color": difference_to_hex(diff, max_diff)
            })

        return {
            "mode": "difference",
            "subject_a": subject_a,
            "subject_b": subject_b,
            "metric": metric,
            "band": band,
            "connections": connections
        }

    # ------------------------------------------------------------------
    # Frontal-Central coherence line plot
    # ------------------------------------------------------------------

    def coherence_plot_config(self):
        """Static config a front-end needs to build the line-plot controls."""
        cfg = self.config.get("coherence_plot", {})
        defaults = dict(cfg.get("defaults", {}))
        control_subject = str(defaults.get("control_subject", "")).casefold()
        if control_subject in {
            "average: typically developing",
            "average: td",
            "control_avg",
        }:
            defaults["control_subject"] = "Average: Typically Developing (TD)"
        return {
            "title": cfg.get("title", "Coherence Plots"),
            "defaults": defaults,
            "series": cfg.get("series", {}),
            "groups": [g["name"] for g in cfg.get("groups", [])],
        }

    def coherence_line_plot(self, pre, post, metric, band, control=None):
        if metric == "Aperiodic":
            return self.aperiodic_line_plot(
                pre,
                post,
                control
            )
        """Data for the pre/post/control coherence line plot.

        Returns one entry per group (e.g. Left / Right Frontal-Central),
        each with the x-axis pair labels and the three series' values.
        JSON-serializable.
        """
        cfg = self.config.get("coherence_plot", {})
        defaults = cfg.get("defaults", {})
        control = control or defaults.get(
            "control_subject",
            "Average: Typically Developing (TD)",
        )

        groups = []
        for group in cfg.get("groups", []):
            pairs = group["pairs"]
            groups.append({
                "name": group["name"],
                "pairs": pairs,
                "pre": self.data.get_metric_series(pre, metric, band, pairs),
                "post": self.data.get_metric_series(post, metric, band, pairs),
                "control": self.data.get_metric_series(control, metric, band, pairs)
            })

        return {
            "title": cfg.get("title", "Frontal-Central Coherence Plots"),
            "band": band,
            "subjects": {"pre": pre, "post": post, "control": control},
            "series": cfg.get("series", {}),
            "groups": groups,
        }
        
    def aperiodic_line_plot(self, pre, post, control=None):
        cfg = self.config.get("lobes", {})

        groups = []

        for lobe, info in cfg.items():

            electrodes = info["electrodes"]

            groups.append({
                "name": lobe.capitalize(),
                "pairs": electrodes,
                "pre": self.data.get_electrode_series(
                    pre,
                    electrodes
                ),
                "post": self.data.get_electrode_series(
                    post,
                    electrodes
                ),
                "control": self.data.get_electrode_series(
                    control,
                    electrodes
                ) if control else []
            })

        return {
            "title": "Aperiodic Slope by Region",
            "band": None,
            "subjects": {
                "pre": pre,
                "post": post,
                "control": control
            },
            "series": self.config.get("coherence_plot", {}).get("series", {}),
            "groups": groups
        }

