"""Minimal PySide6 desktop application for Groupy."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from concurrent.futures import CancelledError
from io import BytesIO
import importlib.util
import sys
from pathlib import Path
from threading import Event
from typing import Any

from groupy.chem import ensure_mol
from groupy.gp_counter import Counter
from groupy.api import calculate_many_smiles, count_many_smiles, predict_many_smiles
from groupy.io import load_smiles_file, write_records_csv
from groupy.prediction import MGModel, ModelRegistry

INSTALL_HINT = (
    "PySide6 is required for the Groupy desktop GUI. "
    "Install it with `python -m pip install -e \".[gui]\"`."
)


def is_pyside6_available() -> bool:
    """Return whether PySide6 can be imported in the current environment."""
    return importlib.util.find_spec("PySide6") is not None


def calculate_records(
    smiles_values: list[str],
    *,
    parameter_type: str = "step_wise",
    check_hydrocarbon: bool = True,
    extended: bool = False,
) -> list[dict[str, Any]]:
    """Calculate properties for a list of SMILES strings."""
    return calculate_many_smiles(
        smiles_values, parameter_type=parameter_type,
        check_hydrocarbon=check_hydrocarbon, extended=extended,
    )


def count_records(
    smiles_values: Iterable[str],
    *,
    include_zero: bool = False,
    include_smiles: bool = True,
    fingerprint_version: str = "current",
) -> list[dict[str, Any]]:
    """Count groups for a list of SMILES strings."""
    return count_many_smiles(
        smiles_values, include_zero=include_zero, include_smiles=include_smiles,
        fingerprint_version=fingerprint_version,
    )


def load_smiles_text(path: str | Path) -> str:
    """Load a SMILES file and return text suitable for the GUI editor."""
    values = load_smiles_file(path, preserve_missing=True)
    if any(len(value.splitlines()) > 1 for value in values):
        raise ValueError("Each SMILES cell must fit on one line.")
    # splitlines() ignores a final newline, even when the last imported row was empty.
    return "\n".join(values) + ("\n" if values and not values[-1] else "")


def render_smiles_png(smiles: str, *, width: int = 360, height: int = 280,
                      group: str | None = None, fingerprint_version: str = "current") -> bytes:
    """Render one SMILES string to PNG bytes using RDKit."""
    from rdkit.Chem import Draw

    molecule = ensure_mol(smiles)
    atoms = []
    if group:
        matches = Counter(fingerprint_version=fingerprint_version).matched_atoms(molecule)
        atoms = sorted({i for match in matches.get(group, ()) for i in match})
    image = Draw.MolToImage(molecule, size=(width, height), highlightAtoms=atoms)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main(argv: list[str] | None = None, *, registry: ModelRegistry | None = None) -> int:
    """Run the desktop GUI."""
    parser = argparse.ArgumentParser(prog="Groupy-GUI", description="Launch the Groupy desktop GUI.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether GUI dependencies are installed without launching a window.",
    )
    args = parser.parse_args(argv)

    if not is_pyside6_available():
        print(INSTALL_HINT, file=sys.stderr)
        return 1

    if args.check:
        print("PySide6 is available.")
        return 0

    from PySide6 import QtCore, QtGui, QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = _create_main_window(QtCore, QtGui, QtWidgets, registry=registry)
    window.show()
    return app.exec()


def _create_main_window(QtCore: Any, QtGui: Any, QtWidgets: Any, *, registry: ModelRegistry | None = None):
    from groupy.gui.results import STATUS_LABELS, ResultsModel, review_text

    models = registry or ModelRegistry()

    class BatchWorker(QtCore.QObject):
        finished = QtCore.Signal(object, str)
        failed = QtCore.Signal(str)
        progress = QtCore.Signal(int)
        stopped = QtCore.Signal()

        def __init__(self, smiles_values, operation, message):
            super().__init__()
            self._smiles_values = smiles_values
            self._operation = operation
            self._message = message
            self.cancel = Event()

        def _inputs(self):
            total = len(self._smiles_values)
            for i, value in enumerate(self._smiles_values):
                if self.cancel.is_set():
                    raise CancelledError()
                if i % max(1, total // 100) == 0:
                    self.progress.emit(i)
                yield value
            if self.cancel.is_set():
                raise CancelledError()

        @QtCore.Slot()
        def run(self):
            try:
                records = self._operation(self._inputs())
                if not self.cancel.is_set():
                    self.progress.emit(len(records))
                    self.finished.emit(records, self._message)
            except CancelledError:
                pass
            except Exception as exc:
                self.failed.emit(str(exc))
            finally:
                self.stopped.emit()

    class GroupyMainWindow(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self._records: list[dict[str, Any]] = []
            self._record_smiles_values: list[str] = []
            self._pending_smiles_values: list[str] = []
            self._export_name = "groupy_results.csv"
            self._count_version = None
            self._closing = False
            self._structure_pixmap = None
            self._worker = None
            self._worker_thread = None
            self.setWindowTitle("Groupy")
            self.resize(1180, 720)

            central = QtWidgets.QWidget()
            self.setCentralWidget(central)
            root_layout = QtWidgets.QVBoxLayout(central)
            root_layout.setContentsMargins(14, 14, 14, 14)
            root_layout.setSpacing(10)

            content_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            root_layout.addWidget(content_splitter, stretch=1)

            work_panel = QtWidgets.QWidget()
            work_layout = QtWidgets.QVBoxLayout(work_panel)
            work_layout.setContentsMargins(0, 0, 10, 0)
            work_layout.setSpacing(10)
            content_splitter.addWidget(work_panel)

            preview_panel = QtWidgets.QWidget()
            preview_layout = QtWidgets.QVBoxLayout(preview_panel)
            preview_layout.setContentsMargins(10, 0, 0, 0)
            preview_layout.setSpacing(8)
            content_splitter.addWidget(preview_panel)

            input_label = QtWidgets.QLabel("SMILES")
            work_layout.addWidget(input_label)

            self.smiles_input = QtWidgets.QPlainTextEdit()
            self.smiles_input.setPlaceholderText("Enter one SMILES per line")
            self.smiles_input.setPlainText("C1CCCC1")
            self.smiles_input.setMinimumHeight(96)
            self.smiles_input.textChanged.connect(self._preview_first_input_smiles)
            work_layout.addWidget(self.smiles_input)

            action_layout = QtWidgets.QHBoxLayout()
            work_layout.addLayout(action_layout)

            self.import_button = QtWidgets.QPushButton("Import File")
            self.import_button.clicked.connect(self._import_smiles_file)
            action_layout.addWidget(self.import_button)

            self.calculate_button = QtWidgets.QPushButton("Calculate Properties")
            self.calculate_button.clicked.connect(self._calculate_properties)
            action_layout.addWidget(self.calculate_button)

            self.count_button = QtWidgets.QPushButton("Count Groups")
            self.count_button.clicked.connect(self._count_groups)
            action_layout.addWidget(self.count_button)

            self.export_button = QtWidgets.QPushButton("Export CSV")
            self.export_button.setEnabled(False)
            self.export_button.clicked.connect(self._export_csv)
            action_layout.addWidget(self.export_button)

            self.errors_button = QtWidgets.QPushButton("Export Errors")
            self.errors_button.setEnabled(False)
            self.errors_button.clicked.connect(self._export_errors)
            action_layout.addWidget(self.errors_button)

            action_layout.addStretch(1)

            options_layout = QtWidgets.QHBoxLayout()
            work_layout.addLayout(options_layout)

            options_layout.addWidget(QtWidgets.QLabel("Model"))
            self.model_combo = QtWidgets.QComboBox()
            for info in models.list_models():
                self.model_combo.addItem(info["name"], info["model_id"])
            options_layout.addWidget(self.model_combo)

            self.check_hydrocarbon_box = QtWidgets.QCheckBox("Hydrocarbon check")
            self.check_hydrocarbon_box.setChecked(True)
            options_layout.addWidget(self.check_hydrocarbon_box)

            self.extended_box = QtWidgets.QCheckBox("Extended MG")
            self.extended_box.setToolTip("Additional properties and available simultaneous Tb intervals")
            options_layout.addWidget(self.extended_box)
            self.model_combo.currentIndexChanged.connect(self._sync_model_options)
            options_layout.addStretch(1)

            options_layout = QtWidgets.QHBoxLayout()
            work_layout.addLayout(options_layout)
            options_layout.addWidget(QtWidgets.QLabel("Fingerprint"))
            self.fingerprint_combo = QtWidgets.QComboBox()
            self.fingerprint_combo.addItem("Current", "current")
            self.fingerprint_combo.addItem("Legacy (3.0.0)", "legacy")
            self.fingerprint_combo.setToolTip("Count Groups only. Each prediction model fixes its own inputs.")
            options_layout.addWidget(self.fingerprint_combo)

            self.include_zero_box = QtWidgets.QCheckBox("Show zero groups")
            options_layout.addWidget(self.include_zero_box)

            self.include_smiles_box = QtWidgets.QCheckBox("Include SMILES")
            self.include_smiles_box.setChecked(True)
            options_layout.addWidget(self.include_smiles_box)

            options_layout.addStretch(1)

            self.result_table = QtWidgets.QTableView()
            self.result_table.setAlternatingRowColors(True)
            self.result_table.horizontalHeader().setStretchLastSection(True)
            self.result_table.horizontalHeader().setResizeContentsPrecision(25)
            self.result_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.result_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
            work_layout.addWidget(self.result_table, stretch=1)

            self.preview_label = QtWidgets.QLabel("Structure")
            preview_layout.addWidget(self.preview_label)

            self.structure_view = QtWidgets.QLabel()
            self.structure_view.setAlignment(QtCore.Qt.AlignCenter)
            self.structure_view.setMinimumSize(320, 260)
            self.structure_view.setFrameShape(QtWidgets.QFrame.StyledPanel)
            self.structure_view.setText("No structure")
            preview_layout.addWidget(self.structure_view, stretch=1)

            self.review_title = QtWidgets.QLabel()
            self.review_details = QtWidgets.QPlainTextEdit()
            self.review_details.setReadOnly(True)
            self.review_details.setMinimumHeight(110)
            preview_layout.addWidget(self.review_title)
            preview_layout.addWidget(self.review_details, stretch=1)
            content_splitter.setStretchFactor(0, 4)
            content_splitter.setStretchFactor(1, 2)

            self._busy_controls = [
                self.import_button,
                self.calculate_button,
                self.count_button,
                self.smiles_input,
                self.model_combo,
                self.check_hydrocarbon_box,
                self.extended_box,
                self.fingerprint_combo,
                self.include_zero_box,
                self.include_smiles_box,
            ]
            self._preview_first_input_smiles()

            self.progress = QtWidgets.QProgressBar()
            self.progress.setFormat("%v / %m")
            self.progress.setFixedWidth(200)
            self.cancel_button = QtWidgets.QPushButton("Cancel")
            self.cancel_button.clicked.connect(self._cancel)
            for widget in (self.progress, self.cancel_button):
                self.statusBar().addPermanentWidget(widget)
                widget.hide()
            self.statusBar().showMessage("Ready")

        def _cancel(self):
            if self._worker is not None:
                self._worker.cancel.set()
                self.cancel_button.setEnabled(False)
                self.statusBar().showMessage("Cancelling...")

        def closeEvent(self, event):
            if self._worker_thread is not None:
                self._closing = True
                self._cancel()
                event.ignore()
            else:
                super().closeEvent(event)

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self._refresh_structure_pixmap()

        def _smiles_values(self) -> list[str]:
            values = [line.strip() for line in self.smiles_input.toPlainText().splitlines()]
            if not any(values):
                raise ValueError("Enter at least one SMILES string.")
            return values

        def _sync_model_options(self) -> None:
            is_mg = isinstance(models.get(self.model_combo.currentData()), MGModel)
            self.check_hydrocarbon_box.setEnabled(is_mg)
            self.extended_box.setEnabled(is_mg)

        def _calculate_properties(self) -> None:
            model = models.get(self.model_combo.currentData())
            is_mg = isinstance(model, MGModel)
            check_hydrocarbon = not is_mg or self.check_hydrocarbon_box.isChecked()
            extended = is_mg and self.extended_box.isChecked()
            self._start_worker(
                lambda smiles_values: predict_many_smiles(
                    smiles_values,
                    model=model.model_id,
                    registry=models,
                    check_hydrocarbon=check_hydrocarbon,
                    extended=extended,
                ),
                f"Calculated properties ({model.name})",
                "Calculating properties...",
            )

        def _count_groups(self) -> None:
            include_zero = self.include_zero_box.isChecked()
            include_smiles = self.include_smiles_box.isChecked()
            version = self.fingerprint_combo.currentData()
            self._start_worker(
                lambda smiles_values: count_records(
                    smiles_values,
                    include_zero=include_zero,
                    include_smiles=include_smiles,
                    fingerprint_version=version,
                ),
                f"Counted groups ({version})",
                "Counting groups...",
                export_name=f"groupy_counts_{version}.csv",
                count_version=version,
            )

        def _start_worker(self, operation, done_message: str, progress_message: str,
                          *, export_name: str = "groupy_results.csv", count_version: str | None = None) -> None:
            if self._worker_thread is not None:
                return
            try:
                smiles_values = self._smiles_values()
            except Exception as exc:
                self._show_error(str(exc))
                return

            self._pending_smiles_values = smiles_values
            self._pending_export_name = export_name
            self._pending_count_version = count_version
            self._pending_result = None
            self._pending_error = None
            self.progress.setRange(0, len(smiles_values))
            self.progress.setValue(0)
            self._set_busy(True, progress_message)
            thread = QtCore.QThread(self)
            worker = BatchWorker(smiles_values, operation, done_message)
            worker.moveToThread(thread)

            thread.started.connect(worker.run)
            worker.finished.connect(self._finish_worker)
            worker.failed.connect(self._fail_worker)
            worker.progress.connect(self.progress.setValue)
            worker.stopped.connect(worker.deleteLater)
            worker.stopped.connect(thread.quit)
            thread.finished.connect(thread.deleteLater)
            thread.finished.connect(self._clear_worker)

            self._worker = worker
            self._worker_thread = thread
            thread.start()

        def _finish_worker(self, records: list[dict[str, Any]], message: str) -> None:
            self._pending_result = records, message

        def _fail_worker(self, message: str) -> None:
            self._pending_error = message

        def _clear_worker(self) -> None:
            cancelled = self._worker.cancel.is_set()
            self._worker = None
            self._worker_thread = None
            self._set_busy(False)
            if self._closing:
                self.close()
            elif cancelled:
                self.statusBar().showMessage("Cancelled. Previous results retained.")
            elif self._pending_error is not None:
                self._show_error(self._pending_error)
            elif self._pending_result is not None:
                self._export_name = self._pending_export_name
                self._count_version = self._pending_count_version
                self._show_records(*self._pending_result)
            self._pending_result = None

        def _set_busy(self, busy: bool, message: str | None = None) -> None:
            for control in self._busy_controls:
                control.setEnabled(not busy)
            self.export_button.setEnabled((not busy) and bool(self._records))
            self.errors_button.setEnabled(not busy and any("error" in r for r in self._records))
            self.progress.setVisible(busy)
            self.cancel_button.setVisible(busy)
            self.cancel_button.setEnabled(busy)
            if busy:
                self.statusBar().showMessage(message or "Working...")
            else:
                self._sync_model_options()

        def _show_records(self, records: list[dict[str, Any]], message: str) -> None:
            self._records = records
            self._record_smiles_values = list(self._pending_smiles_values)
            table = self.result_table
            table.setSortingEnabled(False)
            previous = table.model()
            selection = table.selectionModel()
            model = ResultsModel(records, table)
            table.setModel(model)
            if previous is not None:
                previous.deleteLater()
            if selection is not None:
                selection.deleteLater()
            table.selectionModel().currentChanged.connect(self._preview_selected_record)
            table.horizontalHeader().setSortIndicator(-1, QtCore.Qt.AscendingOrder)
            table.setSortingEnabled(True)
            for i, key in enumerate(model.columns):
                if key in ("sample_id", "prediction_status"):
                    label = "Sample" if key == "sample_id" else "Unavailable"
                    table.setColumnWidth(i, table.fontMetrics().horizontalAdvance(label) + 40)
                elif key == "smiles":
                    table.setColumnWidth(i, 165)
                elif key in ("note", "error", "domain_warning"):
                    table.setColumnWidth(i, 230)
                elif not key.startswith(("f_", "s_", "t_")):
                    table.setColumnWidth(i, min(280, max(110, table.fontMetrics().horizontalAdvance(key) + 38)))
            self.export_button.setEnabled(bool(records))
            errors = sum("error" in row for row in records)
            self.errors_button.setEnabled(bool(errors))
            if records and model.columns:
                table.setCurrentIndex(model.index(0, 0))
            else:
                self._preview_first_input_smiles()
            summary = f"{message}: {len(records)} molecule(s), {errors} error(s)"
            if "prediction_status" in model.columns:
                for status in ("review", "partial", "unavailable"):
                    count = sum(r["prediction_status"] == status for r in records)
                    if count:
                        summary += f", {count} {status}"
            self.statusBar().showMessage(summary)

        def _import_smiles_file(self) -> None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self,
                "Import SMILES",
                str(Path.cwd()),
                "SMILES files (*.txt *.csv *.xlsx);;All files (*.*)",
            )
            if not path:
                return
            try:
                text = load_smiles_text(path)
            except Exception as exc:
                self._show_error(str(exc))
                return
            self.smiles_input.setPlainText(text)
            self.statusBar().showMessage(f"Imported {len(text.splitlines())} row(s) from {path}")

        def _export_csv(self) -> None:
            self._save_records(self._records, self._export_name)

        def _export_errors(self) -> None:
            errors = [
                {"sample_id": i, "smiles": self._record_smiles_values[i], "error": row["error"]}
                for i, row in enumerate(self._records) if "error" in row
            ]
            self._save_records(errors, "groupy_errors.csv")

        def _save_records(self, records, filename):
            if not records:
                self._show_error("No results to export.")
                return
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Export CSV", str(Path.cwd() / filename), "CSV files (*.csv)",
            )
            if not path:
                return
            try:
                write_records_csv(records, path)
            except OSError as exc:
                self._show_error(str(exc))
                return
            self.statusBar().showMessage(f"Exported {path}")

        def _show_error(self, message: str) -> None:
            QtWidgets.QMessageBox.warning(self, "Groupy", message)
            self.statusBar().showMessage(message)

        def _preview_first_input_smiles(self) -> None:
            self.review_title.hide()
            self.review_details.hide()
            values = [line.strip() for line in self.smiles_input.toPlainText().splitlines() if line.strip()]
            if not values:
                self._clear_structure("No structure")
                return
            self._show_structure(values[0])

        def _preview_selected_record(self, index, previous) -> None:
            if not index.isValid():
                return
            row = index.data(QtCore.Qt.UserRole)
            key = index.model().columns[index.column()]
            record = self._records[row]
            status = record.get("prediction_status")
            self.review_title.setVisible(status is not None)
            self.review_details.setVisible(status is not None)
            if status is not None:
                self.review_title.setText(f"MG status: {STATUS_LABELS[status]} (sample {row})")
                self.review_details.setPlainText(review_text(record))
            group = None
            if self._count_version and key.startswith(("f_", "s_", "t_")) and self._records[row].get(key):
                group = key
            self._show_structure(self._record_smiles_values[row], group)

        def _show_structure(self, smiles: str, group: str | None = None) -> None:
            self.preview_label.setText(f"Structure: {group}" if group else "Structure")
            try:
                image_bytes = render_smiles_png(smiles, group=group, fingerprint_version=self._count_version or "current")
            except Exception:
                self._clear_structure("Invalid SMILES")
                return
            pixmap = QtGui.QPixmap()
            pixmap.loadFromData(image_bytes, "PNG")
            self._structure_pixmap = pixmap
            self._refresh_structure_pixmap()

        def _refresh_structure_pixmap(self) -> None:
            if self._structure_pixmap is None:
                return
            scaled = self._structure_pixmap.scaled(
                self.structure_view.size(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
            self.structure_view.setPixmap(scaled)

        def _clear_structure(self, message: str) -> None:
            self._structure_pixmap = None
            self.structure_view.clear()
            self.structure_view.setText(message)

    return GroupyMainWindow()
