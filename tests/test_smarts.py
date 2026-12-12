"""Per-group examples and complete decompositions for MG matching regressions."""

import unittest

from rdkit import Chem

from groupy import gp_counter
from scripts.audit_smarts import audit


class SmartsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counter = gp_counter.Counter()

    def count(self, smiles):
        return self.counter.count_a_mol(smiles, clear_mode=True, raise_on_error=True)

    def test_si_examples_and_reporting(self):
        rows = list(audit(trace=True))
        self.assertEqual(len(rows), 424)
        for row in rows:
            with self.subTest(group=row["group"], positive=row["positive"], negative=row["negative"]):
                self.assertTrue(row["positive_smarts"])
                self.assertEqual(row["errors"], "")
        self.assertEqual({r["group"] for r in rows if not r["actual_pos_count"]},
                         {"f_202", "s_129", "s_130"})

    def test_identical_candidates_have_one_assigned_slot(self):
        for smiles, keys in (
            ("CN=NC", ("f_195", "f_202")),
            ("NS(=O)(=O)c1ccccc1", ("s_128", "s_129", "s_130")),
            ("CNS(=O)(=O)c1ccccc1", ("s_128", "s_129", "s_130")),
            ("CN(C)S(=O)(=O)c1ccccc1", ("s_128", "s_129", "s_130")),
        ):
            with self.subTest(smiles=smiles):
                mol = Chem.MolFromSmiles(smiles)
                candidates = [getattr(gp_counter, key)(mol) for key in keys]
                self.assertEqual(candidates, [candidates[0]] * len(keys))
                result = self.count(smiles)
                self.assertEqual({k: result[k] for k in keys if k in result}, {keys[0]: 1})

    def test_hydroxy_acid_hydrogen_boundary(self):
        self.assertEqual(self.count("CC(C)(O)C(=O)O"), {
            "f_001": 2, "f_004": 1, "f_029": 1, "f_031": 1, "s_013": 1, "s_017": 1,
        })
        for smiles in ("OCC(=O)O", "CC(O)C(=O)O"):
            groups = self.count(smiles)
            self.assertEqual({k: v for k, v in groups.items() if k.startswith("s_")}, {"s_029": 1})

    def test_saturated_linkers(self):
        self.assertEqual(self.count("NCC(=O)N"), {"f_054": 1, "f_086": 1})
        self.assertEqual(self.count("C=CSC=C"), {"f_005": 2, "f_185": 1})
        self.assertEqual(self.count("C=C(C)SC(C)=C"), {"f_001": 2, "f_007": 2, "f_185": 1, "s_007": 2})
        self.assertEqual(self.count("C1CCCCC1C(=O)C1CCCCC1"),
                         {"f_168": 10, "f_169": 2, "f_186": 1, "s_091": 2})
        self.assertNotIn("s_086", self.count("CC(=O)NC1CCCCC1"))
        self.assertEqual(self.count("CN(C(=O)C)C1CCCCC1")["s_087"], 1)
        self.assertNotIn("t_033", self.count("c1ccccc1C(=O)C(=O)C(=O)c1ccccc1"))

    def test_cumulated_double_bonds_are_not_isolated_alkenes_or_imines(self):
        for smiles, rules in (
            ("CC=C=CC", (gp_counter.f_008,)),
            ("CC(C)=C=C(C)C", (gp_counter.f_009,)),
            ("C=CN=C=O", (gp_counter.f_067, gp_counter.f_074)),
            ("C=C(C)N=C=O", (gp_counter.f_067, gp_counter.f_075)),
        ):
            with self.subTest(smiles=smiles):
                for rule in rules:
                    self.assertEqual(rule(Chem.MolFromSmiles(smiles))[0], 0)
        # There is no standalone NCO slot. Keep the unsupported part visible.
        self.assertEqual(self.count("C=CN=C=O"), {"f_005": 1, "f_218": 3})

    def test_aromatic_position_requires_closed_six_membered_ring(self):
        for row in ("Cc1c(C)cccccccc1", "Cc1cc(C)ccccccc1", "n1c(C)cccccccc1"):
            with self.subTest(smiles=row):
                self.assertFalse(any(k.startswith("s_") for k in self.count(row)))
        for smiles, key in (
            ("Cc1c(C)cccc1", "s_104"), ("Cc1cc(C)ccc1", "s_105"), ("Cc1ccc(C)cc1", "s_106"),
            ("n1c(C)cccc1", "s_113"), ("n1cc(C)ccc1", "s_114"), ("n1ccc(C)cc1", "s_115"),
        ):
            groups = self.count(smiles)
            self.assertEqual({k: v for k, v in groups.items() if k.startswith("s_")}, {key: 1})
