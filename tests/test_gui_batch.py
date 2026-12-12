"""Exercise Qt selection and worker lifetimes without requiring an interactive desktop."""

import os
import time
import unittest
from threading import Event
from unittest.mock import Mock, patch

from groupy.gui.app import _create_main_window, is_pyside6_available, render_smiles_png


@unittest.skipUnless(is_pyside6_available(), "PySide6 is optional")
class GuiBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6 import QtCore, QtGui, QtWidgets

        cls.qt = QtCore, QtGui, QtWidgets
        with patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"):
            cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.window = _create_main_window(*self.qt)
        self.window._show_error = Mock()
        self.window.show()
        self.app.processEvents()

    def wait_for_job(self):
        deadline = time.monotonic() + 15
        while self.window._worker_thread is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertIsNone(self.window._worker_thread)
        self.window._show_error.assert_not_called()

    def tearDown(self):
        self.window.close()
        self.wait_for_job()
        self.window.deleteLater()
        self.app.processEvents()

    def test_sort_highlight_and_error_export_use_original_rows(self):
        qt = self.qt[0].Qt
        w = self.window
        w.smiles_input.setPlainText("CC(C)C\n\nCCO")
        w.include_smiles_box.setChecked(False)
        w.count_button.click()
        self.wait_for_job()
        self.assertEqual(w.progress.value(), 3)
        table = w.result_table
        model = table.model()
        column = model.columns.index("f_001")
        table.sortByColumn(column, qt.AscendingOrder)
        self.assertEqual(table.currentIndex().data(qt.UserRole), 0)
        self.assertEqual(model.index(0, column).data(qt.UserRole), 2)
        w.fingerprint_combo.setCurrentIndex(1)
        with patch("groupy.gui.app.render_smiles_png", wraps=render_smiles_png) as render:
            table.setCurrentIndex(model.index(0, column))
            render.assert_called_with("CCO", group="f_001", fingerprint_version="current")
            self.assertFalse(w._structure_pixmap.isNull())
        w._save_records = Mock()
        w.errors_button.click()
        rows, filename = w._save_records.call_args.args
        self.assertEqual(filename, "groupy_errors.csv")
        self.assertEqual(rows, [{"sample_id": 1, "smiles": "", "error": w._records[1]["error"]}])
        w.calculate_button.click()
        self.wait_for_job()
        self.assertEqual([r["sample_id"] for r in w._records], [0, 1, 2])
        self.assertIn("error", w._records[1])

    def test_mg_status_tooltips_and_preview_after_sorting(self):
        qt = self.qt[0].Qt
        w = self.window
        w.smiles_input.setPlainText("OO\nO=C(O)CCCC(=O)O\nCCO\ninvalid")
        w.calculate_button.click()
        self.wait_for_job()
        table = w.result_table
        model = table.model()
        self.assertTrue(w.review_details.isVisible())
        self.assertIn("no carbon", w.review_details.toPlainText())
        self.assertIn("1 review", w.statusBar().currentMessage())
        self.assertIn("1 partial", w.statusBar().currentMessage())
        self.assertIn("1 error", w.statusBar().currentMessage())
        self.assertNotIn("property_notes", model.columns)
        table.sortByColumn(model.columns.index("prediction_status"), qt.AscendingOrder)
        target = model.index(model.order.index(1), model.columns.index("Tb/K"))
        self.assertEqual(target.data(qt.ToolTipRole), "Missing Tb: t_001")
        table.setCurrentIndex(target)
        self.assertIn("sample 1", w.review_title.text())
        self.assertIn("Missing Tb: t_001", w.review_details.toPlainText())
        self.assertNotIn("no carbon", w.review_details.toPlainText())
        table.setCurrentIndex(model.index(model.order.index(3), 0))
        self.assertIn("Invalid SMILES", w.review_details.toPlainText())
        w.smiles_input.setPlainText("CCO")
        self.assertFalse(w.review_details.isVisible())
        w.count_button.click()
        self.wait_for_job()
        self.assertFalse(w.review_title.isVisible())
        self.assertNotIn("prediction_status", table.model().columns)

    def test_cancel_retains_results_and_close_waits_for_worker(self):
        w = self.window
        w.count_button.click()
        self.wait_for_job()
        previous = w._records
        for close in (False, True):
            entered, release = Event(), Event()

            def operation(values):
                entered.set()
                release.wait(5)
                return list(values)

            w._start_worker(operation, "done", "busy")
            try:
                self.assertTrue(entered.wait(5))
                self.assertFalse(w.export_button.isEnabled())
                if close:
                    self.assertFalse(w.close())
                    self.assertTrue(w.isVisible())
                else:
                    w.cancel_button.click()
            finally:
                release.set()
            self.wait_for_job()
            self.assertIs(w._records, previous)
            self.assertEqual(w.isVisible(), not close)
            self.assertTrue(w.export_button.isEnabled())
