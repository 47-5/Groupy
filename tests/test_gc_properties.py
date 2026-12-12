"""Regression checks against the 2012 MG tables and targeted structural counterexamples."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd
from rdkit import Chem

from groupy.api import calculate_many_smiles, calculate_smiles
from groupy.cli import main
from groupy.gc_properties import EXTENDED_COLUMNS, missing_coefficients
from groupy.gp_calculator import Calculator
from groupy.gp_counter import Counter, s_009
from groupy.gp_loader import Loader
from groupy.gui.app import calculate_records
from groupy.uncertainty import propagated_standard_error, simultaneous_tb_interval


METHYLPHENANTHRENE = "Cc1ccc2ccc3ccccc3c2c1"
TABLE_6 = {"f_015": 9, "f_016": 4, "f_020": 1, "t_051": 1, "t_053": 1, "t_062": 1}


class FragmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counter = Counter()

    def count(self, molecule):
        return self.counter.count_a_mol(molecule, clear_mode=True, raise_on_error=True)

    def test_table_6_and_renumbered_structure(self):
        mol = Chem.MolFromSmiles(METHYLPHENANTHRENE)
        other = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
        for molecule in (METHYLPHENANTHRENE, other, Chem.AddHs(mol)):
            self.assertEqual(self.count(molecule), TABLE_6)
        fingerprint = self.counter.get_group_fingerprint(mol)
        self.assertEqual(len(fingerprint), 424)
        self.assertEqual(fingerprint[350 + 50], 1)
        self.assertEqual(fingerprint[350 + 61], 1)

    def test_fused_aromatic_rings_not_fusion_atoms(self):
        cases = {
            "c1ccc2ccccc2c1": {"t_051": 2},
            "Cc1cccc2ccccc12": {"t_051": 1, "t_052": 1},
            "Cc1ccc2ccccc2c1": {"t_051": 1, "t_053": 1},
            "c1ccc2cc3ccccc3cc2c1": {"t_051": 2, "t_059": 1},
            "Cc1ccccn1": {},
            "CC1=Cc2ccccc2C1": {"t_014": 1},
            "CC1CCc2ccccc21": {"t_017": 1},
            "C1CCc2ccccc2C1": {},
        }
        for smiles, expected in cases.items():
            with self.subTest(smiles=smiles):
                self.assertEqual({k: v for k, v in self.count(smiles).items() if k.startswith("t_")}, expected)

    def test_unsaturated_and_exocyclic_carbons(self):
        self.assertEqual(self.count("C=CCl"), {"f_005": 1, "f_130": 1, "s_045": 1})
        self.assertEqual(self.count("C=CC=O"), {"f_005": 1, "f_038": 1, "s_048": 1})
        self.assertEqual(self.count("CC=C1CCCCC1")["f_197"], 1)
        self.assertEqual(self.count("CC(C)=C1CCCCC1")["f_200"], 1)
        self.assertEqual(self.count("C1=CCCCC1")["f_171"], 1)
        self.assertEqual(self.count("CC1=C(C)CCCC1")["f_173"], 1)
        self.assertEqual(s_009(Chem.MolFromSmiles("CC=C"))[0], 0)
        self.assertEqual(self.count("CC(C)C=C")["s_009"], 1)

    def test_acid_is_not_an_alcohol(self):
        self.assertEqual(self.count("CC(=O)O"), {"f_001": 1, "f_031": 1})
        self.assertEqual(self.count("OC(=O)C(=O)O"), {"f_031": 2})
        self.assertEqual(self.count("CC(=O)C(=O)O"), {"f_033": 1, "f_031": 1})
        self.assertEqual(self.count("OC(=O)CC(=O)O"), {"f_002": 1, "f_031": 2, "s_027": 1})
        self.assertEqual(self.count("CC(C)O")["s_016"], 1)
        self.assertEqual(self.count("CC(C)(C)O")["s_017"], 1)
        self.assertEqual(self.count("OCCO")["s_021"], 1)
        self.assertEqual(self.count("OCCCO")["t_004"], 1)
        self.assertEqual(self.count("OCC(O)=O")["s_029"], 1)

    def test_larger_fragment_wins_independent_of_priority(self):
        counter = Counter()
        counter.s_order_group_function_order.reverse()
        counts = counter.count_a_mol("CC(N)C(=O)O", clear_mode=True)
        self.assertEqual({k: v for k, v in counts.items() if k.startswith("s_")}, {"s_026": 1})
        for bridge, label in (("O", "t_005"), ("S", "t_006"), ("N", "t_007")):
            counts = self.count("OCC" + bridge + "CCCO")
            self.assertEqual({k: v for k, v in counts.items() if k.startswith("t_")}, {label: 1})

    def test_epoxides_and_secondary_amine(self):
        for smiles in ("CC1OC1C", "CC1(C)OC1"):
            self.assertEqual(self.count(smiles)["f_166"], 1)
        self.assertEqual(self.count("CC1(C)OC1C")["f_167"], 1)
        counts = self.count("C1C(C)OC(C)(C)C1")
        self.assertNotIn("f_167", counts)
        self.assertEqual(counts["f_179"], 1)
        self.assertEqual(self.count("CC(C)(C)NC(C)(C)C")["f_183"], 1)

    def test_aromatic_heteroatoms(self):
        self.assertEqual(self.count("c1ccoc1"), {"f_015": 4, "f_179": 1})
        self.assertEqual(self.count("c1cc[nH]c1"), {"f_015": 4, "f_175": 1})
        self.assertEqual(self.count("c1c[nH]cn1"), {"f_015": 3, "f_019": 1, "f_175": 1})
        self.assertEqual(self.count("c1ccsc1"), {"f_015": 4, "f_181": 1})
        self.assertEqual(self.count("c1ccc2ncccc2c1")["t_051"], 1)
        self.assertEqual(self.count("c1ccc2c(c1)oc1ccccc12")["t_050"], 2)

    def test_strict_fingerprints(self):
        for smiles in ("invalid", "[Xe]"):
            with self.assertRaises(ValueError):
                self.counter.get_group_fingerprint(smiles, strict=True)
        self.assertEqual(self.counter.get_group_fingerprint("CCO", strict=True),
                         self.counter.get_group_fingerprint("CCO"))


class PropertyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calculator = Calculator()

    def test_workbook_missing_and_fitted_zeros(self):
        missing_count = zero_count = 0
        for method in ("step_wise", "simultaneous"):
            params = Loader().load_parameters(method)
            counts = {name: 1 for name in params if name != 1}
            keys = set(params["f_001"]) - {"Group"}
            missing = missing_coefficients(counts, params, method, keys)
            missing_count += sum(len(v) for v in missing.values())
            zero_count += sum(params[g][key] == 0 for g in counts for key in keys)
        self.assertEqual((missing_count, zero_count - missing_count), (6737, 82))

    def test_partial_coverage(self):
        # S4: t_001 Tb is ****, Hfus is a printed 0.0000.
        record = calculate_smiles("O=C(O)CCCC(=O)O")
        self.assertIsNone(record["Tb/K"])
        self.assertIn("Missing Tb: t_001", record["note"])
        self.assertIsNotNone(record["delta_Hfus/(KJ/mol)"])
        self.assertIsNotNone(record["Tc/K"])
        record = calculate_smiles("C=CC=O", parameter_type="simultaneous", check_hydrocarbon=False)
        for key in ("delta_Hf/(KJ/mol)", "delta_Hc/(KJ/mol)", "mass_calorific_value_h/(MJ/kg)", "ISP"):
            self.assertIsNone(record[key])

    def test_incomplete_input_and_log_domain(self):
        for smiles in ("", " ", "[Xe]", "C=C", "C#C", "CC.CC"):
            with self.subTest(smiles=smiles):
                result = self.calculator.calculate_a_mol(smiles, extended=True)
                self.assertIn("error", result)
                self.assertEqual(result["logKow"], "?")
                self.assertEqual(result["Tb_95_low/K"], "?")
                with self.assertRaises(ValueError):
                    self.calculator.calculate_a_mol(smiles, raise_on_error=True)
        record = calculate_smiles("CC1OC1C", parameter_type="simultaneous", extended=True)
        self.assertIsNone(record["Tm/K"])
        self.assertIn("Tm outside model domain", record["note"])
        self.assertIn("Fig. S7", record["note"])

    def test_liquid_volume_and_density(self):
        record = calculate_smiles("CCO", parameter_type="simultaneous")
        volume = record["molar_volume/(cm3/mol)(default298K)"]
        self.assertAlmostEqual(volume, 1000 * (0.0123 + 0.0238 + 0.0166 + 0.0042))
        self.assertEqual(record["density/(g/cm3)"], round(46.069 / volume, 3))
        self.assertFalse(set(record).intersection(EXTENDED_COLUMNS.values()))

    def test_stepwise_extended_from_s2(self):
        record = calculate_smiles("CCO", extended=True)
        expected = {
            "logKow": 0.2051, "delta_Hvap_Tb/(kJ/mol)": 36.3140,
            "delta_Svap_Tb/(J/mol/K)": 103.1499, "Hansen_D/(MPa^0.5)": 15.5915,
            "Hansen_P/(MPa^0.5)": 6.8102, "Hansen_H/(MPa^0.5)": 13.7960,
            "Hildebrand/(MPa^0.5)": 21.8711, "acentric_factor": 0.532298,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(record[key], value)
        self.assertIsNone(record["autoignition_temperature/K"])
        self.assertIsNone(record["Tb_standard_error/K"])
        self.assertIn("requires simultaneous", record["note"])

    def test_simultaneous_extended_from_s5(self):
        rows = calculate_records(["CCO", "CCCCCC"], extended=True, parameter_type="simultaneous")
        ait = 71.2584 * 10 ** -(-0.3516 + 0.1009 - 0.1516) + 525.93 - 57.8605 + 2.6047 + 32.3056
        self.assertAlmostEqual(rows[0]["autoignition_temperature/K"], ait, places=4)
        self.assertAlmostEqual(rows[0]["logKow"], -0.0099)
        self.assertAlmostEqual(rows[1]["acentric_factor"], 0.302154)
        self.assertIsNone(rows[0]["Tb_95_low/K"])

    def test_cli_and_batch(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["calculate", "--smiles", METHYLPHENANTHRENE, "--parameter-type", "simultaneous", "--extended"])
        self.assertEqual(json.loads(output.getvalue())["Tb/K"], 619.089)
        rows = calculate_many_smiles(["invalid", "CCO"], extended=True)
        self.assertEqual(rows[0]["logKow"], "?")
        self.assertEqual(rows[1]["logKow"], 0.2051)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "in.txt"
            source.write_text("CCO\nCC(=O)O\n", encoding="utf-8")
            target = Path(folder) / "out.csv"
            for method in (self.calculator.calculate_mols, self.calculator.calculate_mols_parallel):
                method(source, target, extended=True, verbose=False)
                df = pd.read_csv(target)
                self.assertEqual(df["logKow"][0], 0.2051)
                self.assertTrue(pd.isna(df["delta_Hvap_Tb/(kJ/mol)"][1]))


class UncertaintyTests(unittest.TestCase):
    def test_tables_6_to_8(self):
        prediction = calculate_smiles(METHYLPHENANTHRENE, parameter_type="simultaneous", extended=True)
        self.assertAlmostEqual(prediction["Tb/K"], 619.09, places=2)
        # Recomputed from the printed matrix, not the rounded SE in the text.
        self.assertEqual(prediction["Tb_standard_error/K"], 3.3238)
        self.assertEqual(prediction["Tb_95_low/K"], 612.5726)
        self.assertEqual(prediction["Tb_95_high/K"], 625.6064)
        self.assertIsNone(prediction["flash_point/K"])
        self.assertIsNone(calculate_smiles(METHYLPHENANTHRENE, extended=True)["Tb_95_low/K"])

    def test_label_alignment_and_covariance_cross_terms(self):
        se = propagated_standard_error({"a": 2, "b": 1}, ["b", "a"], [[9, -1], [-1, 4]])
        self.assertAlmostEqual(se, math.sqrt(21))
        with self.assertRaisesRegex(ValueError, "Missing covariance"):
            simultaneous_tb_interval({"f_001": 2})
        result = simultaneous_tb_interval({"f_001": 2}, labels=["f_001", "Tb0"],
                                          covariance=[[0, 0], [0, 1]])
        self.assertAlmostEqual(result["Tb_standard_error/K"], math.log(2 * 0.9218), places=4)

    def test_bad_covariance_is_rejected(self):
        for matrix in ([[1]], [[1, 0], [2, 1]], [[1, 2], [2, 1]], [[math.nan, 0], [0, 1]]):
            with self.assertRaises(ValueError):
                propagated_standard_error({"a": 1}, ["a", "b"], matrix)
