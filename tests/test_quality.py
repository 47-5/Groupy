"""Input quality and accepted group assignments across API, files and CLI."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import pandas as pd

from groupy.api import count_many_smiles, count_smiles
from groupy.cli import main
from groupy.exceptions import InvalidSmilesError
from groupy.gp_counter import Counter
from groupy.gui.app import load_smiles_text
from groupy.io import load_smiles_file


class QualityTests(unittest.TestCase):
    def test_current_is_strict_without_changing_historical_replay(self):
        current, legacy = Counter(), Counter(fingerprint_version="legacy")
        for value in ("", "invalid", "CC.CC", "[Xe]"):
            with self.subTest(value=value), self.assertRaises(InvalidSmilesError):
                current.get_group_fingerprint(value)
            with self.assertRaises(InvalidSmilesError):
                legacy.get_group_fingerprint(value, strict=True)
        self.assertEqual(current.get_group_fingerprint("invalid", strict=False), [0] * 424)
        self.assertEqual(legacy.get_group_fingerprint("CC.CC")[0], 4)
        current.f_order_group_function_order = []
        with self.assertRaisesRegex(InvalidSmilesError, "coverage"):
            current.get_group_fingerprint("CCO")
        self.assertEqual(count_smiles("CC.CC", strict=False)["f_001"], 4)
        with self.assertRaisesRegex(InvalidSmilesError, "connected"):
            count_many_smiles(["CCO", "CC.CC"], continue_on_error=False)

    def test_rejected_rows_are_not_zero_vectors(self):
        rows = count_many_smiles(["CCO", None, "", "CC.CC", "[Xe]", "CCO"], include_zero=True)
        self.assertEqual(rows[0], rows[-1])
        self.assertNotIn("error", rows[0])
        for row in rows[1:-1]:
            self.assertTrue(row["error"])
            self.assertEqual(sum(value is None for k, value in row.items() if k.startswith(("f_", "s_", "t_"))), 424)
        self.assertEqual(set(count_smiles("invalid", include_smiles=False)), {"error"})
        with self.assertRaises(TypeError):
            count_many_smiles("CCO")

    def test_input_positions_and_missing_cells(self):
        with tempfile.TemporaryDirectory() as folder:
            frame = pd.DataFrame({"id": range(4), "smiles": ["CCO", None, "NA", None]})
            path = Path(folder) / "data.csv"
            frame.to_csv(path, index=False)
            frame.to_excel(path.with_suffix(".xlsx"), index=False)
            path.with_suffix(".txt").write_text("CCO\n\nNA\n\n", encoding="utf-8")
            for suffix in (".txt", ".csv", ".xlsx"):
                file = path.with_suffix(suffix)
                expected = ["CCO", "", "NA", ""]
                self.assertEqual(load_smiles_file(file, preserve_missing=True), expected)
                self.assertEqual(load_smiles_text(file).splitlines(), expected)
            self.assertEqual(load_smiles_file(path), ["CCO"])

    def test_count_exports_keep_rows_and_fail_fast_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "smiles.csv", Path(folder) / "result.csv"
            source.write_text("smiles\nCCO\n\nCCO\n", encoding="utf-8")
            args = ["count", "--input", str(source), "--output", str(target), "--include-zero"]
            self.assertEqual(main(args), 0)
            with target.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["f_001"] for row in rows], ["1", "", "1"])
            self.assertIn("Invalid SMILES", rows[1]["error"])
            exported = target.read_bytes()
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main([*args, "--strict"]), 1)
            self.assertEqual(target.read_bytes(), exported)
            counter = Counter()
            for method in (counter.count_mols, counter.count_mols_parallel):
                result = method(source, target, verbose=False)
                self.assertEqual(len(result), 3)
                self.assertTrue(pd.isna(result.loc[1, "f_001"]))
                previous = target.read_bytes()
                with self.assertRaises(InvalidSmilesError):
                    method(source, target, verbose=False, continue_on_error=False)
                self.assertEqual(target.read_bytes(), previous)

    def test_highlights_use_accepted_not_all_candidate_matches(self):
        current = Counter()
        matches = current.matched_atoms("CC(=O)C")
        self.assertEqual(len(matches["f_001"]), 1)
        self.assertFalse(set(matches["f_001"][0]).intersection(matches["f_033"][0]))
        self.assertNotIn("s_017", current.matched_atoms("CC(=O)O"))
        legacy = Counter(fingerprint_version="legacy")
        self.assertEqual(legacy.matched_atoms("CC(=O)O")["s_017"], [(1, 3)])
        with self.assertRaises(InvalidSmilesError):
            current.matched_atoms("invalid")
        self.assertEqual(current.count_a_mol("CCO")["f_001"], 1)
