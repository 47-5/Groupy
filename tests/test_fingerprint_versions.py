"""Compatibility checks for old trained models and default current counts."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rdkit import Chem

from groupy.api import calculate_smiles, count_many_smiles, count_smiles
from groupy.cli import main
from groupy.gp_counter import Counter
from groupy.gui.app import count_records
from groupy.io import load_smiles_file


EXAMPLE = Path(__file__).resolve().parents[1] / "manual" / "example" / "main_-4"
ACID = "CC(=O)O"
CURRENT = {"f_001": 1, "f_031": 1}
LEGACY = {**CURRENT, "s_017": 1}


class FingerprintVersionTests(unittest.TestCase):
    def test_replay_archived_386_by_424_matrix(self):
        counter = Counter(fingerprint_version="legacy")
        smiles = load_smiles_file(EXAMPLE / "SMILES.txt")
        self.assertEqual(len(smiles), 386)
        with (EXAMPLE / "batch_count_result_mpi.csv").open(encoding="utf-8", newline="") as stream:
            reference = csv.DictReader(stream)
            keys = reference.fieldnames[1:-2]
            self.assertEqual(len(keys), 424)
            self.assertEqual(keys, list(counter.init_result))
            self.assertEqual(keys, list(Counter().init_result))
            for index, (smi, row) in enumerate(zip(smiles, reference, strict=True)):
                with self.subTest(index=index, smiles=smi):
                    self.assertEqual(int(row["index"]), index)
                    self.assertEqual(counter.get_group_fingerprint(smi), [int(row[k]) for k in keys])

    def test_rule_sets_do_not_leak_between_instances(self):
        current = Counter()
        legacy = Counter(fingerprint_version="legacy")
        self.assertEqual(current.fingerprint_version, "current")
        self.assertEqual(legacy.fingerprint_version, "legacy")
        for counter, expected in ((current, CURRENT), (legacy, LEGACY), (current, CURRENT)):
            self.assertEqual(count_smiles(ACID, include_smiles=False, counter=counter), expected)
        self.assertEqual(count_smiles(ACID, include_smiles=False), CURRENT)
        self.assertEqual(count_smiles(ACID, include_smiles=False, fingerprint_version="legacy"), LEGACY)
        for smi, key in (("Cc1ccc2ccc3ccccc3c2c1", "t_051"), ("OCCOCCCO", "t_008")):
            self.assertNotEqual(current.count_a_mol(smi)[key], legacy.count_a_mol(smi)[key])
        result = calculate_smiles("Cc1ccc2ccc3ccccc3c2c1", parameter_type="simultaneous")
        self.assertEqual(result["Tb/K"], 619.089)

    def test_explicit_hydrogens_and_opt_in_strictness(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        legacy = Counter(fingerprint_version="legacy")
        self.assertEqual(legacy.count_a_mol(mol, clear_mode=True), {"f_001": 1, "f_002": 1, "f_218": 7})
        self.assertEqual(Counter().get_group_fingerprint(mol, strict=True), Counter().get_group_fingerprint("CCO"))
        self.assertEqual(legacy.get_group_fingerprint("c1ccoc1")[217], 1)
        with self.assertRaisesRegex(ValueError, "f_218"):
            legacy.get_group_fingerprint("c1ccoc1", strict=True)
        with self.assertRaises(ValueError):
            legacy.get_group_fingerprint("invalid", strict=True)

    def test_unknown_or_conflicting_version(self):
        with self.assertRaisesRegex(ValueError, "fingerprint_version"):
            Counter(fingerprint_version="legcy")
        with self.assertRaisesRegex(ValueError, "fingerprint_version"):
            count_many_smiles([], fingerprint_version="")
        with self.assertRaisesRegex(ValueError, "conflicts"):
            count_smiles(ACID, counter=Counter(fingerprint_version="legacy"), fingerprint_version="current")

    def test_gui_and_batch_api(self):
        for method in (count_records, count_many_smiles):
            self.assertEqual(method([ACID], include_smiles=False), [CURRENT])
            self.assertEqual(method([ACID], include_smiles=False, fingerprint_version="legacy"), [LEGACY])
            rows = method([ACID, "CCO"], include_zero=True, include_smiles=False, fingerprint_version="legacy")
            self.assertEqual([len(row) for row in rows], [424, 424])
            self.assertEqual([row["s_017"] for row in rows], [1, 0])

    def test_cli_and_file_paths(self):
        for options, expected in (([], CURRENT), (["--fingerprint-version", "legacy"], LEGACY)):
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["count", "--smiles", ACID, "--no-smiles", *options]), 0)
            self.assertEqual(json.loads(output.getvalue()), expected)
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "smiles.txt", Path(folder) / "counts.csv"
            source.write_text(f"{ACID}\nCCO\n", encoding="utf-8")
            self.assertEqual(main(["count", "--input", str(source), "--output", str(target),
                                   "--fingerprint-version", "legacy", "--include-zero", "--no-smiles"]), 0)
            with target.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            counter = Counter(fingerprint_version="legacy")
            self.assertEqual(list(rows[0]), list(counter.init_result))
            self.assertEqual([row["s_017"] for row in rows], ["1", "0"])
            for method in (counter.count_mols, counter.count_mols_parallel):
                self.assertEqual(method(source, target, verbose=False)["s_017"].tolist(), [1, 0])
