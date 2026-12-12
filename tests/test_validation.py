"""Test report semantics with synthetic data and replay the cited fusion measurements."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from rdkit import Chem
from rdkit.Chem import Descriptors

from scripts.validate_properties import evaluate, main, metrics, read_measurements

FUSION = Path(__file__).resolve().parents[1] / "manual" / "validation" / "fusion.csv"


class ValidationTests(unittest.TestCase):
    def test_metrics_use_only_predictions_but_coverage_counts_all_rows(self):
        rows = [{"value": 1, "prediction": 2}, {"value": 3, "prediction": 2},
                {"value": 10, "prediction": None}]
        self.assertEqual(metrics(rows), {"total": 3, "predicted": 2, "coverage": 2 / 3,
                                         "mae": 1, "rmse": 1, "r2": 0})
        self.assertIsNone(metrics(rows[:1])["r2"])
        self.assertIsNone(metrics([rows[0], rows[0]])["r2"])
        self.assertIsNone(metrics([{"value": 0.1, "prediction": 1}] * 3)["r2"])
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

    def test_paired_metrics_use_common_measurements_not_common_molecules(self):
        def predict(inputs, *, model, extended):
            self.assertEqual(inputs, ["CC", "CO"])
            meta = dict(model_version="test", fingerprint_version="current", note="missing")
            return [{**meta, "Tm/K": 100, "Tb/K": None if model == "mg-stepwise" else 150},
                    {**meta, "Tm/K": 200 if model == "mg-stepwise" else None, "Tb/K": None}]

        observations = [dict(smiles=s, property=k, value=y, category="test", source="test")
                        for s, k, y in [("CC", "Tm/K", 101), ("CC", "Tm/K", 103),
                                        ("CO", "Tm/K", 250), ("CC", "Tb/K", 150)]]
        with patch("scripts.validate_properties.predict_many_smiles", side_effect=predict):
            report = evaluate(observations)
        self.assertEqual(report["summary"][0]["predicted"], 3)
        self.assertEqual([d["paired"] for d in report["details"]], [True, True, False, False] * 2)
        self.assertEqual([d["residual"] for d in report["details"][:4]], [-1, -3, -50, None])
        for row in report["paired_summary"]:
            if row["property"] == "Tm/K":
                self.assertEqual((row["predicted"], row["total"], row["mae"]), (2, 3, 2))
            else:
                self.assertEqual(row["coverage"], 0)
                self.assertIsNone(row["mae"])

    def test_fusion_reference_inputs_and_coverage(self):
        rows = read_measurements(FUSION)
        self.assertEqual(len(rows), 46)
        for key in ("Tm/K", "delta_Hfus/(KJ/mol)"):
            subset = [r for r in rows if r["property"] == key]
            self.assertEqual(len({r["smiles"] for r in subset}), 23)
            alkanes = {r["smiles"] for r in subset if r["category"] == "n-alkane"}
            self.assertEqual(alkanes, {"C" * n for n in range(14, 31)})
        heat = {r["smiles"]: r["value"] for r in rows if r["property"] == "delta_Hfus/(KJ/mol)"}
        for n, per_gram in [(10, 167.97), (14, 195.44), (16, 211.85)]:
            smiles = "C" * n + "(=O)O"
            mass = Descriptors.MolWt(Chem.MolFromSmiles(smiles))
            self.assertAlmostEqual(heat[smiles], per_gram * mass / 1000, places=3)
        self.assertEqual(heat["C" * 22], 48.5)  # Fusion alone, not the sum with solid transitions.
        report = evaluate(rows)
        self.assertEqual(report["summary"], report["paired_summary"])
        overall = [r for r in report["summary"] if r["category"] is None]
        self.assertEqual(len(overall), 4)
        for row in overall:
            self.assertEqual((row["predicted"], row["total"]), (23, 23))

    def test_paired_csv_matches_json_and_protects_existing_output(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "data.csv"
            source.write_text("smiles,property,value,source,category\nCCO,Tb/K,350,test,alcohol\n"
                              "invalid,Tb/K,355,test,other\n", encoding="utf-8")
            report = Path(folder) / "report.json"
            table = Path(folder) / "paired.csv"
            args = [str(source), "--output", str(report), "--paired-csv"]
            with redirect_stderr(io.StringIO()):
                for target in (source, report):
                    with self.assertRaises(SystemExit):
                        main([*args, str(target)])
                    self.assertFalse(report.exists())
            main([*args, str(table)])
            groups = json.loads(report.read_text(encoding="utf-8"))["paired_summary"]
            with table.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            for group, row in zip(groups, rows, strict=True):
                self.assertEqual(row["category"], group["category"] or "")
                self.assertEqual(row["r2"], "")
                self.assertAlmostEqual(float(row["coverage"]), group["coverage"])
                if group["mae"] is None:
                    self.assertEqual(row["mae"], "")
                else:
                    self.assertAlmostEqual(float(row["mae"]), group["mae"], places=6)

    def test_require_source_exact_units_and_finite_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.csv"
            path.write_text("smiles,property,value,source,category,value\nCC,Tb/K,1,test,a,2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_measurements(path)
            for line in ("CC,Tb/C,1,test,alkane", "CC,Tb/K,NaN,test,alkane", "CC,Tb/K,1,,alkane", ""):
                path.write_text("smiles,property,value,source,category\n" + line, encoding="utf-8")
                with self.subTest(line=line), self.assertRaises(ValueError):
                    read_measurements(path)
