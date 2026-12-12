"""Small synthetic fixtures for the optional, offline CritProp import."""

import csv
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from groupy.chem import ensure_mol
from scripts.prepare_critprop import COLUMNS, category, measurements, read_archive


def fixture(*smiles, ref="['3-expt', '9']"):
    columns = ["smiles", *COLUMNS, *(key.split()[0] + " all reference" for key in COLUMNS)]
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(columns)
    for value in smiles:
        writer.writerow([value, 310, "", 42, 20, ref, "", "['8']", "['2']"])
    stream.seek(0)
    return stream


class CritPropTests(unittest.TestCase):
    def test_keep_reference_numbers_units_and_missing_values(self):
        rows = list(measurements(fixture("CCO\nCCO", "\n\nCCOCC")))
        self.assertEqual(len(rows), 6)
        self.assertEqual([(r["property"], r["value"]) for r in rows[:3]],
                         [("Tb/K", 310), ("Pc/bar", 42), ("delta_Hvap_Tb/(kJ/mol)", 20)])
        self.assertEqual(rows[0]["smiles"], "CCO")
        self.assertEqual(rows[0]["source"], "10.5281/zenodo.8072892 record 0 refs 3-expt;9")
        self.assertEqual(rows[3]["smiles"], "CCOCC")
        self.assertIn("record 1 ", rows[3]["source"])

    def test_fail_on_duplicate_or_ambiguous_structures_and_estimates(self):
        for stream in (fixture("CCO", "OCC"), fixture("CCO\nCCC"), fixture(""), fixture("CCO CCC"),
                       fixture("CCO", ref="['3-est']"), fixture("CCO", ref="[]")):
            with self.subTest(stream=stream), self.assertRaises(ValueError):
                list(measurements(stream))

    def test_subsets_are_distinct_from_mg_rules(self):
        examples = {"alkane": ["CCC", "CC(C)C"], "cycloalkane": ["C1CCCCC1"],
                    "aromatic-hydrocarbon": ["Cc1ccccc1"], "alcohol": ["CCO", "OC1CCCC1"],
                    "ether": ["CCOCC", "C1CCOC1"], "ketone": ["CC(=O)C", "O=C1CCCC1"],
                    "carbon-free": ["O", "OO", "II"],
                    "other": ["CC=O", "Oc1ccccc1", "COc1ccccc1", "CC(=O)O", "C=C", "CC[O-]"]}
        for expected, inputs in examples.items():
            for value in inputs:
                with self.subTest(value=value):
                    self.assertEqual(category(ensure_mol(value)), expected)

    def test_unrecognized_archive_fails_before_parsing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.zip"
            path.write_bytes(b"wrong version")
            with self.assertRaisesRegex(ValueError, "CritProp_v1.1.0"):
                read_archive(path)
