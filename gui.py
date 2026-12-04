import os

from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QComboBox,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QTabWidget,
    QDialog,
    QFormLayout,
    QLineEdit,
    QPushButton,
    QFileDialog,
    QDialogButtonBox,
    QMessageBox,
    QInputDialog,
    QProgressDialog,
)

from PyQt6.QtCore import Qt, QThread, pyqtSignal

from electrode_map import ElectrodeMap
from data_manager import DataManager
from backend import EEGBackend
from coherence_plot_tab import CoherencePlotTab
from auth import admin_credentials_configured, verify_admin_credentials


class AdminLoginDialog(QDialog):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Admin Login")
        form = QFormLayout(self)
        self.username = QLineEdit()
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow("Username:", self.username)
        form.addRow("Password:", self.password)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def accept(self):
        if verify_admin_credentials(self.username.text(), self.password.text()):
            self.password.clear()
            super().accept()
            return
        self.password.clear()
        QMessageBox.warning(self, "Admin Login", "Invalid username or password.")


class SubjectInfoDialog(QDialog):

    def __init__(self, parent=None, record=None):
        super().__init__(parent)
        self.setWindowTitle("Subject Information")
        self.edf_paths = []
        form = QFormLayout(self)

        self.subject = QLineEdit()
        self.subject.setText(record.get("subject", "") if record else "")
        form.addRow("Subject:", self.subject)

        diagnosis_widget = QWidget()
        diagnosis_layout = QHBoxLayout(diagnosis_widget)
        diagnosis_layout.setContentsMargins(0, 0, 0, 0)
        selected = set(record.get("dx", [])) if record else set()
        self.diagnoses = {}
        for diagnosis in ("ASD", "SA", "Ep", "TD"):
            checkbox = QCheckBox(diagnosis)
            checkbox.setChecked(diagnosis in selected)
            self.diagnoses[diagnosis] = checkbox
            diagnosis_layout.addWidget(checkbox)
        form.addRow("Dx:", diagnosis_widget)

        self.other_dx = QLineEdit()
        self.other_dx.setText(record.get("other_dx", "") if record else "")
        form.addRow("Other symptoms:", self.other_dx)

        self.age = QLineEdit()
        self.age.setText(record.get("age", "") if record else "")
        form.addRow("Age:", self.age)

        self.gender = QLineEdit()
        self.gender.setText(record.get("gender", "") if record else "")
        form.addRow("Gender:", self.gender)

        self.meds = QLineEdit()
        self.meds.setText(record.get("meds", "") if record else "")
        form.addRow("Meds:", self.meds)

        self.files_label = QLabel("No new EDF files selected")
        choose_files = QPushButton("Choose EDF files...")
        choose_files.clicked.connect(self._choose_files)
        file_widget = QWidget()
        file_layout = QVBoxLayout(file_widget)
        file_layout.setContentsMargins(0, 0, 0, 0)
        file_layout.addWidget(choose_files)
        file_layout.addWidget(self.files_label)
        form.addRow("Recordings:", file_widget)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _choose_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select EDF recordings", "", "EDF recordings (*.edf)"
        )
        if paths:
            self.edf_paths = paths
            self.files_label.setText(
                f"{len(paths)} EDF file(s) selected; their metrics will be averaged."
            )

    def subject_info(self):
        return {
            "subject": self.subject.text().strip(),
            "dx": [
                diagnosis for diagnosis, checkbox in self.diagnoses.items()
                if checkbox.isChecked()
            ],
            "other_dx": self.other_dx.text().strip(),
            "age": self.age.text().strip(),
            "gender": self.gender.text().strip(),
            "meds": self.meds.text().strip(),
        }


class SubjectOperation(QThread):
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def run(self):
        try:
            self.succeeded.emit(self.operation())
        except Exception as exc:
            self.failed.emit(str(exc))


class EEGPanel(QWidget):
    """One patient view: a subject dropdown stacked above an electrode map.

    The panel owns its own ElectrodeMap; metric and band are pushed in from
    the parent window (shared across all panels) via set_metric_band().
    """

    def __init__(self, config, subjects, data_manager,
                 label="Patient", default_subject=None):
        super().__init__()

        self.data_manager = data_manager
        self._metric = None
        self._band = None

        layout = QVBoxLayout()
        self.setLayout(layout)

        header = QHBoxLayout()
        header.addWidget(QLabel(label + ":"))

        self.subject_dropdown = QComboBox()
        self.subject_dropdown.addItems(subjects)
        if default_subject:
            self.subject_dropdown.setCurrentText(default_subject)
        header.addWidget(self.subject_dropdown)
        header.addStretch()

        layout.addLayout(header)

        self.map = ElectrodeMap(config)
        layout.addWidget(self.map)

        self.subject_dropdown.currentTextChanged.connect(self.refresh)

    def set_metric_band(self, metric, band):
        self._metric = metric
        self._band = band
        self.refresh()

    def current_subject(self):
        return self.subject_dropdown.currentText()

    def refresh(self):
        if self._metric is None or self._band is None:
            return

        connections = self.data_manager.get_connections(
            self.current_subject(),
            self._metric,
            self._band
        )

        self.map.set_connections(connections, self._metric)


class MainWindow(QMainWindow):

    def __init__(self, config):
        super().__init__()

        self.config = config

        window_cfg = config.get("window", {})
        self.setWindowTitle(window_cfg.get("title", "EEG Vistool"))
        self.resize(
            window_cfg.get("width", 1000),
            window_cfg.get("height", 800)
        )

        self.data_manager = DataManager(config)
        # Backend shares the same DataManager (workbooks loaded once) and
        # powers the coherence plot tab — the same surface a web front-end uses.
        self.backend = EEGBackend(config, data=self.data_manager)
        self._admin_authenticated = False
        subjects = self.data_manager.get_subjects()

        # -------------------------
        # Tabbed interface
        # -------------------------

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        comparison = QWidget()
        layout = QVBoxLayout()
        comparison.setLayout(layout)
        self.tabs.addTab(comparison, "Connectivity")

        # -------------------------
        # Lobe toggles (shared across both panels)
        # -------------------------

        self.lobe_layout = QHBoxLayout()
        self.lobe_layout.addWidget(QLabel("Lobes:"))
        layout.addLayout(self.lobe_layout)

        self.lobe_checkboxes = {}

        for lobe, lobe_cfg in config["lobes"].items():

            cb = QCheckBox(lobe.capitalize())
            cb.setChecked(lobe_cfg.get("visible", True))

            cb.stateChanged.connect(
                lambda state, l=lobe: self.toggle_lobe(l, state == 2)
            )

            self.lobe_layout.addWidget(cb)
            self.lobe_checkboxes[lobe] = cb

        self.lobe_layout.addStretch()

        # -------------------------
        # Metric + band selectors (shared, so the comparison is apples-to-apples)
        # -------------------------

        controls = QHBoxLayout()

        metrics_cfg = config.get("metrics", {})
        controls.addWidget(QLabel("Metric:"))
        self.metric_dropdown = QComboBox()
        self.metric_dropdown.addItems(
            metrics_cfg.get("options", ["Coherence", "DAI"])
        )
        if metrics_cfg.get("default"):
            self.metric_dropdown.setCurrentText(metrics_cfg["default"])
        controls.addWidget(self.metric_dropdown)

        bands_cfg = config.get("bands", {})
        controls.addWidget(QLabel("Band:"))
        self.band_dropdown = QComboBox()
        self.band_dropdown.addItems(
            bands_cfg.get("options", ["Alpha", "Beta", "Delta", "Theta", "Gamma"])
        )
        if bands_cfg.get("default"):
            self.band_dropdown.setCurrentText(bands_cfg["default"])
        controls.addWidget(self.band_dropdown)

        controls.addStretch()
        layout.addLayout(controls)

        # -------------------------
        # Two patient panels, side by side
        # -------------------------

        default_a = subjects[0] if subjects else None
        default_b = subjects[1] if len(subjects) > 1 else default_a

        self.panels = [
            EEGPanel(config, subjects, self.data_manager,
                     label="Patient A", default_subject=default_a),
            EEGPanel(config, subjects, self.data_manager,
                     label="Patient B", default_subject=default_b),
        ]

        panel_row = QHBoxLayout()
        for panel in self.panels:
            panel_row.addWidget(panel)
        layout.addLayout(panel_row)

        # -------------------------
        # Signals
        # -------------------------

        self.metric_dropdown.currentTextChanged.connect(self.update_band_options)
        self.metric_dropdown.currentTextChanged.connect(self.update_all)
        self.band_dropdown.currentTextChanged.connect(self.update_all)
        self.update_band_options(self.metric_dropdown.currentText())

        # initial draw
        self.update_all()

        # -------------------------
        # Coherence plot tab
        # -------------------------

        self.coherence_tab = CoherencePlotTab(self.backend)
        self.tabs.addTab(self.coherence_tab, "Coherence Plot")

        subject_actions = QHBoxLayout()
        subject_actions.addWidget(QLabel("Subjects:"))
        upload_button = QPushButton("Upload Subject")
        update_button = QPushButton("Update Subject Info")
        delete_button = QPushButton("Delete Subject")
        subject_actions.addWidget(upload_button)
        subject_actions.addWidget(update_button)
        subject_actions.addWidget(delete_button)
        subject_actions.addStretch()
        self.tabs.widget(0).layout().insertLayout(0, subject_actions)
        upload_button.clicked.connect(self.upload_subject)
        update_button.clicked.connect(self.update_subject)
        delete_button.clicked.connect(self.delete_subject)

    def _run_subject_operation(
        self, operation, success_message,
        progress_message="Calculating metrics and updating diagnosis averages..."
    ):
        progress = QProgressDialog(
            progress_message,
            None,
            0,
            0,
            self,
        )
        progress.setWindowTitle("Updating Dataset")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)
        self.operation_thread = SubjectOperation(operation)

        def finish(_result):
            progress.close()
            self.refresh_subjects()
            QMessageBox.information(self, "Dataset Updated", success_message)

        def fail(message):
            progress.close()
            QMessageBox.critical(self, "Dataset Update Failed", message)

        self.operation_thread.succeeded.connect(finish)
        self.operation_thread.failed.connect(fail)
        progress.show()
        self.operation_thread.start()

    def _prompt_subject(self):
        records = self.data_manager.get_subject_records()
        if not records:
            QMessageBox.information(self, "No Subjects", "There are no editable subjects.")
            return None
        names = [record["subject"] for record in records]
        name, accepted = QInputDialog.getItem(
            self, "Choose Subject", "Subject:", names, 0, False
        )
        if not accepted:
            return None
        return next(record for record in records if record["subject"] == name)

    def _ensure_admin_authenticated(self):
        if self._admin_authenticated:
            return True
        if not admin_credentials_configured():
            QMessageBox.critical(
                self,
                "Admin Authentication Unavailable",
                "Set ADMIN_USERNAME and ADMIN_PASSWORD before managing subjects.",
            )
            return False
        dialog = AdminLoginDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        self._admin_authenticated = True
        return True

    def upload_subject(self):
        if not self._ensure_admin_authenticated():
            return
        dialog = SubjectInfoDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        info = dialog.subject_info()
        if not dialog.edf_paths:
            QMessageBox.warning(self, "EDF Required", "Select at least one EDF file.")
            return
        names = [os.path.basename(path) for path in dialog.edf_paths]

        def create(replace=False):
            return self.backend.create_subject(
                info, dialog.edf_paths, names, replace=replace
            )

        editable_names = {
            record["subject"].casefold()
            for record in self.data_manager.get_subject_records()
        }
        all_names = {name.casefold() for name in self.data_manager.get_subjects()}
        if info["subject"].casefold() in all_names and info["subject"].casefold() not in editable_names:
            QMessageBox.warning(
                self, "Reserved Subject Name",
                "Diagnosis average and imported aggregate names cannot be replaced."
            )
            return
        if info["subject"].casefold() in editable_names:
            answer = QMessageBox.question(
                self,
                "Subject Name Conflict",
                f"{info['subject']} already exists. Replace all existing subject data?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            self._run_subject_operation(
                lambda: create(replace=True), "Subject data was replaced."
            )
            return
        self._run_subject_operation(
            create, "Subject was added and diagnosis averages were updated."
        )

    def update_subject(self):
        if not self._ensure_admin_authenticated():
            return
        record = self._prompt_subject()
        if record is None:
            return
        dialog = SubjectInfoDialog(self, record)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        has_new_edfs = bool(dialog.edf_paths)
        answer = QMessageBox.question(
            self,
            "Recalculate Metrics" if has_new_edfs else "Update Subject Info",
            (
                "Recalculate this subject's metrics from the uploaded EDF files "
                "and update diagnosis averages?"
                if has_new_edfs else
                "Save the subject information without recalculating metrics? "
                "Diagnosis averages will still be updated."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        info = dialog.subject_info()
        paths = dialog.edf_paths or None
        names = [os.path.basename(path) for path in dialog.edf_paths] if paths else None
        self._run_subject_operation(
            lambda: self.backend.update_subject(
                record["subject"], info, paths, names
            ),
            (
                "Subject information, metrics, and diagnosis averages were updated."
                if has_new_edfs else
                "Subject information and diagnosis averages were updated."
            ),
            (
                "Calculating metrics and updating diagnosis averages..."
                if has_new_edfs else
                "Updating subject information and diagnosis averages..."
            ),
        )

    def delete_subject(self):
        if not self._ensure_admin_authenticated():
            return
        record = self._prompt_subject()
        if record is None:
            return
        answer = QMessageBox.question(
            self,
            "Confirm Permanent Deletion",
            f"Permanently delete {record['subject']} and all associated data?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._run_subject_operation(
            lambda: self.backend.delete_subject(record["subject"]),
            "Subject was deleted and diagnosis averages were updated.",
        )

    def refresh_subjects(self):
        subjects = self.data_manager.get_subjects()
        for panel in self.panels:
            current = panel.current_subject()
            dropdown = panel.subject_dropdown
            dropdown.blockSignals(True)
            dropdown.clear()
            dropdown.addItems(subjects)
            if current in subjects:
                dropdown.setCurrentText(current)
            dropdown.blockSignals(False)
            panel.refresh()
        self.coherence_tab.refresh_subjects()

    def toggle_lobe(self, lobe, state: bool):
        for panel in self.panels:
            panel.map.toggle_lobe(lobe, state)

    def update_band_options(self, metric):
        bands = self.config.get("bands", {}).get(
            "options", ["Alpha", "Beta", "Delta", "Theta", "Gamma"]
        )
        current = self.band_dropdown.currentText()
        self.band_dropdown.blockSignals(True)
        if metric == "Aperiodic":
            self.band_dropdown.clear()
            self.band_dropdown.addItem("Broadband")
            self.band_dropdown.setEnabled(False)
        elif metric == "GC-DAI":
            self.band_dropdown.clear()
            self.band_dropdown.addItems(["Broadband"] + bands)
            self.band_dropdown.setEnabled(True)
            self.band_dropdown.setCurrentText(
                "Broadband"
            )
        else:
            self.band_dropdown.clear()
            self.band_dropdown.addItems(bands)
            self.band_dropdown.setEnabled(True)
            default = self.config.get("bands", {}).get("default", bands[0])
            self.band_dropdown.setCurrentText(current if current in bands else default)
        self.band_dropdown.blockSignals(False)

    def update_all(self):
        metric = self.metric_dropdown.currentText()
        band = self.band_dropdown.currentText()

        for panel in self.panels:
            panel.set_metric_band(metric, band)
