"""Unified prediction contract. The callbacks below are fixtures, not published models."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from groupy import __version__
from groupy.api import calculate_many_smiles, list_models, predict_many_smiles, predict_smiles
from groupy.cli import main
from groupy.gp_counter import Counter
from groupy.prediction import BatchModel, ModelRegistry, Sample


def example(predict_batch, **options):
    return BatchModel(
        model_id="test", name="Test only", version="1", outputs=("value",),
        predict_batch=predict_batch, **options,
    )


class PredictionTests(unittest.TestCase):
    def test_mg_compatibility_and_metadata(self):
        inputs = ["CCO", "invalid", "Cc1ccc2ccc3ccccc3c2c1"]
        self.assertEqual([m["model_id"] for m in list_models()], ["mg-stepwise", "mg-simultaneous"])
        for key, parameter in (("mg-stepwise", "step_wise"), ("mg-simultaneous", "simultaneous")):
            rows = predict_many_smiles(iter(inputs), model=key, extended=True, check_hydrocarbon=False)
            expected = calculate_many_smiles(inputs, parameter_type=parameter, extended=True, check_hydrocarbon=False)
            for index, row in enumerate(rows):
                self.assertEqual(row.pop("sample_id"), index)
                self.assertEqual(row.pop("model_id"), key)
                self.assertEqual(row.pop("model_version"), __version__)
                self.assertEqual(row.pop("fingerprint_version"), "current")
                self.assertIn(row.pop("prediction_status"), {"review", "partial", "error", "no_flags"})
                self.assertIsInstance(row.pop("property_notes"), dict)
                self.assertIsInstance(row.pop("domain_warning"), str)
            self.assertEqual(rows, expected)
        self.assertEqual(predict_smiles("CCO")["model_id"], "mg-stepwise")
        self.assertEqual(rows[2]["Tb/K"], 619.089)

    def test_pinned_fingerprints_and_batch_alignment(self):
        for version, expected in (("current", 0), ("legacy", 1)):
            registry = ModelRegistry()
            callback = Mock(return_value=[{"sample_id": 4, "value": 2}, {"sample_id": 0, "value": expected}])
            registry.register(example(callback, fingerprint_version=version))
            self.assertEqual(list_models(registry=registry)[-1]["input"], "fingerprint")
            rows = predict_many_smiles(["CC(=O)O", "invalid", "[Xe]", "C.C", "CCO"],
                                       model="test", registry=registry)
            counter = Counter(fingerprint_version=version)
            callback.assert_called_once_with([Sample(0, counter.get_group_fingerprint("CC(=O)O")),
                                              Sample(4, counter.get_group_fingerprint("CCO"))])
            self.assertEqual([row["value"] for row in rows], [expected, None, None, None, 2])
            self.assertEqual([row["fingerprint_version"] for row in rows], [version] * 5)
            self.assertIn("Invalid SMILES", rows[1]["error"])
            self.assertIn("f_218", rows[2]["error"])
            self.assertIn("connected", rows[3]["error"])
            self.assertEqual(rows[-1]["smiles"], "CCO")
            self.assertEqual(rows[-1]["model_version"], "1")

    def test_duplicate_smiles_reordered_outputs_and_rejected_id(self):
        registry = ModelRegistry()
        callback = Mock(return_value=[{"sample_id": 2, "value": 6}, {"sample_id": 0, "value": 5}])
        registry.register(example(callback, build_graph=lambda mol: mol.GetNumAtoms()))
        values = ["CCO", "", "CCO"]
        rows = predict_many_smiles(values, model="test", registry=registry)
        callback.assert_called_once_with([Sample(0, 3), Sample(2, 3)])
        self.assertEqual([(r["sample_id"], r["value"]) for r in rows], [(0, 5), (1, None), (2, 6)])
        callback.return_value = [{"sample_id": 1, "value": 6}, {"sample_id": 0, "value": 5}]
        with self.assertRaisesRegex(ValueError, "sample_id 1"):
            predict_many_smiles(values, model="test", registry=registry)

    def test_graph_inputs_bypass_mg_and_keep_order(self):
        def build_graph(mol):
            if mol.GetNumAtoms() == 2:
                raise ValueError("Unsupported by test graph")
            return [atom.GetAtomicNum() for atom in mol.GetAtoms()]

        registry = ModelRegistry()
        callback = Mock(return_value=[{"sample_id": 2, "value": 6}, {"sample_id": 0, "value": 54}])
        registry.register(example(callback, build_graph=build_graph))
        self.assertEqual(list_models(registry=registry)[-1]["input"], "graph")
        with patch("groupy.prediction.Counter", side_effect=AssertionError("unexpected fingerprint")):
            rows = predict_many_smiles(["[Xe]", "CO", "CCO"], model="test", registry=registry)
        callback.assert_called_once_with([Sample(0, [54]), Sample(2, [6, 6, 8])])
        self.assertIsNone(rows[0]["fingerprint_version"])
        self.assertEqual(rows[1]["error"], "Unsupported by test graph")
        self.assertEqual(rows[-1]["value"], 6)
        json.dumps(rows, allow_nan=False)

    def test_empty_and_invalid_batches_skip_inference(self):
        callback = Mock()
        registry = ModelRegistry()
        registry.register(example(callback, fingerprint_version="current"))
        self.assertEqual(predict_many_smiles([], model="test", registry=registry), [])
        self.assertIn("error", predict_smiles("invalid", model="test", registry=registry))
        callback.assert_not_called()
        with self.assertRaises(TypeError):
            predict_many_smiles("CCO")

    def test_model_contract_and_isolated_registry(self):
        registry = ModelRegistry()
        model = example(Mock(), fingerprint_version="legacy")
        registry.register(model)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            registry.register(model)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            predict_smiles("CCO", model="test")
        with self.assertRaisesRegex(ValueError, "only to MG"):
            predict_smiles("CCO", registry=registry, model="test", extended=True)
        for options in ({}, {"fingerprint_version": "unknown"},
                        {"build_graph": Mock(), "fingerprint_version": "legacy"}):
            with self.assertRaises(ValueError):
                example(Mock(), **options)
        with self.assertRaisesRegex(ValueError, "outputs"):
            BatchModel(model_id="bad", name="bad", version="1", outputs=("model_id",),
                       predict_batch=Mock(), fingerprint_version="current")

    def test_reject_bad_output_without_silent_fallback(self):
        for bad in ([], [{"sample_id": 0, "value": 1}] * 2, [{"sample_id": 0, "wrong": 1}],
                    [{"sample_id": 0, "value": float("nan")}], [{"sample_id": 0, "value": True}],
                    [{"sample_id": 0, "value": "bad"}], [{"value": 1}], [{"sample_id": 1, "value": 1}],
                    [{"sample_id": False, "value": 0}], [{"sample_id": "0", "value": 1}]):
            registry = ModelRegistry()
            registry.register(example(Mock(return_value=bad), build_graph=lambda mol: mol))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                predict_smiles("CCO", model="test", registry=registry)
        broken = ModelRegistry()
        broken.register(example(Mock(side_effect=RuntimeError("inference failed")), build_graph=lambda mol: mol))
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            predict_smiles("CCO", model="test", registry=broken)

    def test_model_cli(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["models"]), 0)
        self.assertEqual(json.loads(out.getvalue()), list_models())
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["predict", "--smiles", "CCO"]), 0)
        self.assertEqual(json.loads(out.getvalue()), predict_smiles("CCO"))
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "inputs.txt", Path(folder) / "results.csv"
            source.write_text("CCO\ninvalid\n", encoding="utf-8")
            self.assertEqual(main(["predict", "--input", str(source), "--output", str(target),
                                   "--model", "mg-simultaneous", "--extended"]), 0)
            with target.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["model_id"] for r in rows], ["mg-simultaneous"] * 2)
            self.assertIn("logKow", rows[0])
            self.assertIn("Invalid SMILES", rows[1]["error"])
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(main(["predict", "--smiles", "CCO", "--model", "unknown"]), 1)
        self.assertIn("Unknown prediction model", err.getvalue())

    def test_custom_cli_uses_the_supplied_registry(self):
        registry = ModelRegistry()
        registry.register(example(lambda batch: [{"sample_id": s.sample_id, "value": s.features} for s in batch],
                                  build_graph=lambda mol: mol.GetNumAtoms()))
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["models"], registry=registry), 0)
        self.assertEqual(json.loads(out.getvalue())[-1]["model_id"], "test")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["predict", "--smiles", "CCO", "--model", "test"], registry=registry), 0)
        self.assertEqual(json.loads(out.getvalue())["value"], 3)
