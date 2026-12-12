"""MG review flags, explanations and serialization across public entry points."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from groupy.api import calculate_smiles, predict_many_smiles, predict_smiles
from groupy.cli import main
from groupy.prediction import BatchModel, ModelRegistry
from scripts.validate_properties import evaluate


class MGDiagnosticsTests(unittest.TestCase):
    def test_missing_parameters_are_specific_to_each_property(self):
        row = predict_smiles("O=C(O)CCCC(=O)O", extended=True)
        self.assertEqual(row["prediction_status"], "partial")
        self.assertIsNone(row["Tb/K"])
        self.assertEqual(row["property_notes"]["Tb/K"], "Missing Tb: t_001")
        self.assertNotIn("Tc/K", row["property_notes"])
        self.assertNotIn("delta_Hfus/(KJ/mol)", row["property_notes"])
        extended = predict_smiles("CC(C)c1ccccc1", extended=True)
        self.assertIn("f_022,s_066", extended["property_notes"]["delta_Hvap_Tb/(kJ/mol)"])
        self.assertNotIn("Tb/K", extended["property_notes"])
        empty = predict_smiles("CN(C)C")
        self.assertEqual(empty["prediction_status"], "unavailable")
        self.assertNotIn("error", empty)
        self.assertIn("Vm", empty["property_notes"]["density/(g/cm3)"])

    def test_review_flags_do_not_override_numeric_results_or_errors(self):
        rows = predict_many_smiles(["OO", "CCO", "[Na+]", "[CH2]C", "C[N+](=O)[O-]", "CC.CC", "invalid"])
        self.assertEqual(rows[0]["prediction_status"], "review")
        self.assertIn("no carbon", rows[0]["domain_warning"])
        self.assertIsInstance(rows[0]["Tb/K"], float)
        self.assertEqual(rows[1]["domain_warning"], "")
        self.assertIn("net charge +1", rows[2]["domain_warning"])
        self.assertIn("unpaired electrons", rows[3]["domain_warning"])
        self.assertEqual(rows[4]["domain_warning"], "")  # Neutral despite separate formal charges.
        for row in rows[-2:]:
            self.assertEqual(row["prediction_status"], "error")
            self.assertTrue(row["error"])
            self.assertEqual(row["property_notes"], {})
        legacy = calculate_smiles("OO")
        self.assertEqual(legacy["Tb/K"], rows[0]["Tb/K"])
        self.assertIn("no carbon", legacy["note"])
        self.assertFalse({"domain_warning", "prediction_status", "property_notes"}.intersection(legacy))

    def test_missing_intervals_and_skipped_options_are_not_failed_properties(self):
        for model in ("mg-stepwise", "mg-simultaneous"):
            row = predict_smiles("CCO", model=model, extended=True)
            self.assertEqual(row["prediction_status"], "no_flags")
            self.assertIn("hydrocarbon check", row["property_notes"]["delta_Hc/(KJ/mol)"])
            self.assertIn("Table 7", row["property_notes"]["Tb_95_low/K"])
            self.assertNotIn("Tb/K", row["property_notes"])
        example = predict_smiles("Cc1ccc2ccc3ccccc3c2c1", model="mg-simultaneous", extended=True)
        self.assertIsNotNone(example["Tb_95_low/K"])
        self.assertNotIn("Tb_95_low/K", example["property_notes"])
        self.assertIn("AiT2", example["property_notes"]["autoignition_temperature/K"])
        disabled = predict_smiles("CCO", check_hydrocarbon=False)
        self.assertEqual(disabled["prediction_status"], "review")
        self.assertIn("disabled", disabled["property_notes"]["delta_Hc/(KJ/mol)"])

    def test_review_nonmissing_values_and_separate_formula_failures(self):
        row = predict_smiles("CC(F)(F)F")
        self.assertGreaterEqual(row["Tb/K"], row["Tc/K"])
        self.assertEqual(row["prediction_status"], "review")
        for key in ("Tc/K", "Tb/K"):
            self.assertIn("temperature order", row["property_notes"][key])
        row = predict_smiles("CC1OC1C", model="mg-simultaneous", extended=True)
        self.assertEqual(row["prediction_status"], "review")
        self.assertIsNone(row["Tm/K"])
        self.assertIn("outside model domain", row["property_notes"]["Tm/K"])
        self.assertIn("Fig. S7", row["property_notes"]["autoignition_temperature/K"])

    def test_cli_json_and_csv_preserve_property_map(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["predict", "--smiles", "OO"]), 0)
        self.assertEqual(json.loads(out.getvalue())["prediction_status"], "review")
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.txt"
            dest = Path(folder) / "predictions.csv"
            source.write_text("invalid\nO=C(O)CCCC(=O)O\nCCO\n", encoding="utf-8")
            self.assertEqual(main(["predict", "--input", str(source), "--output", str(dest)]), 0)
            with dest.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["prediction_status"] for r in rows], ["error", "partial", "no_flags"])
            self.assertIn("t_001", json.loads(rows[1]["property_notes"])["Tb/K"])
            self.assertEqual(json.loads(rows[0]["property_notes"]), {})

    def test_validation_reports_target_property_reason(self):
        rows = [dict(smiles="O=C(O)CCCC(=O)O", property=k, value=300, source="test", category="test")
                for k in ("Tb/K", "Tc/K")]
        details = evaluate(rows)["details"]
        self.assertEqual(details[0]["reason"], "Missing Tb: t_001")
        self.assertNotIn("reason", details[1])
        self.assertEqual(details[1]["prediction_status"], "partial")
        self.assertTrue(details[1]["paired"])

    def test_custom_models_do_not_inherit_mg_flags(self):
        registry = ModelRegistry()
        registry.register(BatchModel(model_id="custom", name="Custom", version="1", outputs=("value",),
                                     build_graph=lambda mol: mol.GetNumAtoms(),
                                     predict_batch=lambda batch: [{"sample_id": 0, "value": batch[0].features}]))
        row = predict_smiles("OO", model="custom", registry=registry)
        self.assertEqual(row["value"], 2)
        self.assertFalse({"prediction_status", "domain_warning", "property_notes"}.intersection(row))
