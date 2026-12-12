"""Synthetic measurements test the reporting code, not chemical accuracy."""

import tempfile
import unittest
from pathlib import Path

from scripts.validate_properties import evaluate, metrics, read_measurements


class ValidationTests(unittest.TestCase):
    def test_metrics_use_only_predictions_but_coverage_counts_all_rows(self):
        rows = [{"value": 1, "prediction": 2}, {"value": 3, "prediction": 2},
                {"value": 10, "prediction": None}]
        self.assertEqual(metrics(rows), {"total": 3, "predicted": 2, "coverage": 2 / 3,
                                         "mae": 1, "rmse": 1, "r2": 0})
        self.assertIsNone(metrics(rows[:1])["r2"])
        self.assertIsNone(metrics([rows[0], rows[0]])["r2"])
        self.assertIsNone(metrics(rows[2:])["rmse"])

    def test_both_fits_keep_repeated_and_failed_measurements(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.csv"
            path.write_text("smiles,property,value,source,category\n"
                            "CCO,Tb/K,1,test,alcohol\nCCO,Tb/K,2,test,alcohol\n"
                            "invalid,Tb/K,3,test,invalid\nCCO,Tc/K,4,test,alcohol\n", encoding="utf-8")
            report = evaluate(read_measurements(path))
        self.assertEqual(len(report["details"]), 8)
        for model in ("mg-stepwise", "mg-simultaneous"):
            groups = {(r["property"], r["category"]): r for r in report["summary"] if r["model_id"] == model}
            self.assertEqual(groups["Tb/K", None]["coverage"], 2 / 3)
            self.assertEqual(groups["Tb/K", "invalid"]["coverage"], 0)
            self.assertEqual(groups["Tc/K", None]["total"], 1)
            failed = next(r for r in report["details"] if r["model_id"] == model and r["measurement_id"] == 2)
            self.assertIn("Invalid SMILES", failed["reason"])
            self.assertEqual(failed["source"], "test")

    def test_require_source_exact_units_and_finite_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.csv"
            for line in ("CC,Tb/C,1,test,alkane", "CC,Tb/K,NaN,test,alkane", "CC,Tb/K,1,,alkane", ""):
                path.write_text("smiles,property,value,source,category\n" + line, encoding="utf-8")
                with self.subTest(line=line), self.assertRaises(ValueError):
                    read_measurements(path)
