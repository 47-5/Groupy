import logging
from pathlib import Path

from tqdm import tqdm
from rdkit import Chem
import pandas as pd
from joblib import Parallel, delayed

from groupy.chem import ensure_mol
from groupy.exceptions import InvalidSmilesError
from groupy.gp_loader import Loader
from groupy.io import load_smiles_file

# Re-export the original named functions for callers and existing imports.
from groupy.matching.first_order import (
    find_ring_atoms, has_non_aromatic_neighbor, is_in_same_ring,
    f_001, f_002, f_003, f_004, f_005, f_006, f_007, f_008, f_009, f_010, f_011, f_012,
    f_013, f_014, f_015, f_016, f_017, f_018, f_019, f_020, f_021, f_022, f_023, f_024,
    f_025, f_026, f_027, f_028, f_029, f_030, f_031, f_032, f_033, f_034, f_035, f_036,
    f_037, f_038, f_039, f_040, f_041, f_042, f_043, f_044, f_045, f_046, f_047, f_048,
    f_049, f_050, f_051, f_052, f_053, f_054, f_055, f_056, f_057, f_058, f_059, f_060,
    f_061, f_062, f_063, f_064, f_065, f_066, f_067, f_068, f_069, f_070, f_071, f_072,
    f_073, f_074, f_075, f_076, f_077, f_078, f_079, f_080, f_081, f_082, f_083, f_084,
    f_085, f_086, f_087, f_088, f_089, f_090, f_091, f_092, f_093, f_094, f_095, f_096,
    f_097, f_098, f_099, f_100, f_101, f_102, f_103, f_104, f_105, f_106, f_107, f_108,
    f_109, f_110, f_111, f_112, f_113, f_114, f_115, f_116, f_117, f_118, f_119, f_120,
    f_121, f_122, f_123, f_124, f_125, f_126, f_127, f_128, f_129, f_130, f_131, f_132,
    f_133, f_134, f_135, f_136, f_137, f_138, f_139, f_140, f_141, f_142, f_143, f_144,
    f_145, f_146, f_147, f_148, f_149, f_150, f_151, f_152, f_153, f_154, f_155, f_156,
    f_157, f_158, f_159, f_160, f_161, f_162, f_163, f_164, f_165, f_166, f_167, f_168,
    f_169, f_170, f_171, f_172, f_173, f_174, f_175, f_176, f_177, f_178, f_179, f_180,
    f_181, f_182, f_183, f_184, f_185, f_186, f_187, f_188, f_189, f_190, f_191, f_192,
    f_193, f_194, f_195, f_196, f_197, f_198, f_199, f_200, f_201, f_202, f_203, f_204,
    f_205, f_206, f_207, f_208, f_209, f_210, f_211, f_212, f_213, f_214, f_215, f_216,
    f_217, f_218, f_219, f_220,
)
from groupy.matching.second_order import (
    s_001, s_002, s_003, s_004, s_005, s_006, s_007, s_008, s_009, s_010, s_011, s_012,
    s_013, s_014, s_015, s_016, s_017, s_018, s_019, s_020, s_021, s_022, s_023, s_024,
    s_025, s_026, s_027, s_028, s_029, s_030, s_031, s_032, s_033, s_034, s_035, s_036,
    s_037, s_038, s_039, s_040, s_041, s_042, s_043, s_044, s_045, s_046, s_047, s_048,
    s_049, s_050, s_051, s_052, s_053, s_054, s_055, s_056, s_057, s_058, s_059, s_060,
    s_061, s_062, s_063, s_064, s_065, s_066, s_067, s_068, s_069, s_070, s_071, s_072,
    s_073, s_074, s_075, s_076, s_077, s_078, s_079, s_080, s_081, s_082, s_083, s_084,
    s_085, s_086, s_087, s_088, s_089, s_090, s_091, s_092, s_093, s_094, s_095, s_096,
    s_097, s_098, s_099, s_100, s_101, s_102, s_103, s_104, s_105, s_106, s_107, s_108,
    s_109, s_110, s_111, s_112, s_113, s_114, s_115, s_116, s_117, s_118, s_119, s_120,
    s_121, s_122, s_123, s_124, s_125, s_126, s_127, s_128, s_129, s_130,
)
from groupy.matching.third_order import (
    t_001, t_002, t_003, t_004, t_005, t_006, t_007, t_008, t_009, t_010, t_011, t_012,
    t_013, t_014, t_015, t_016, t_017, t_018, t_019, t_020, t_021, t_022, t_023, t_024,
    t_025, t_026, t_027, t_028, t_029, t_030, t_031, t_032, t_033, t_034, t_035, t_036,
    t_037, t_038, t_039, t_040, t_041, t_042, t_043, t_044, t_045, t_046, t_047, t_048,
    t_049, t_050, t_051, t_052, t_053, t_054, t_055, t_056, t_057, t_058, t_059, t_060,
    t_061, t_062, t_063, t_064, t_065, t_066, t_067, t_068, t_069, t_070, t_071, t_072,
    t_073, t_074,
)


__all__ = ["Counter", ]
logger = logging.getLogger(__name__)


def _report_progress(message, verbose):
    logger.info(message)
    if verbose:
        print(message)


class Counter:
    """Count MG groups. Use 'legacy' only to reproduce 3.0.0 model inputs."""

    def __init__(self, *, fingerprint_version="current"):
        if fingerprint_version not in ("current", "legacy"):
            raise ValueError("fingerprint_version must be 'current' or 'legacy'.")
        self._fingerprint_version = fingerprint_version
        self._matched_atoms = None
        self.loader = Loader()
        self.result = None
        if fingerprint_version == "legacy":
            from groupy._legacy_fingerprint import legacy_rules

            first, second, third = legacy_rules()
            self.f_order_group_function, self.f_order_group_function_order = first
            self.s_order_group_function, self.s_order_group_function_order = second
            self.t_order_group_function, self.t_order_group_function_order = third
            self.init_result = {rule.__name__: 0 for rules, _ in (first, second, third) for rule in rules}
            return

        self.init_result = {
            'f_001': 0, 'f_002': 0, 'f_003': 0, 'f_004': 0, 'f_005': 0, 'f_006': 0, 'f_007': 0, 'f_008': 0, 'f_009': 0,
            'f_010': 0, 'f_011': 0, 'f_012': 0, 'f_013': 0, 'f_014': 0, 'f_015': 0, 'f_016': 0, 'f_017': 0, 'f_018': 0,
            'f_019': 0, 'f_020': 0, 'f_021': 0, 'f_022': 0, 'f_023': 0, 'f_024': 0, 'f_025': 0, 'f_026': 0, 'f_027': 0,
            'f_028': 0, 'f_029': 0, 'f_030': 0, 'f_031': 0, 'f_032': 0, 'f_033': 0, 'f_034': 0, 'f_035': 0, 'f_036': 0,
            'f_037': 0, 'f_038': 0, 'f_039': 0, 'f_040': 0, 'f_041': 0, 'f_042': 0, 'f_043': 0, 'f_044': 0, 'f_045': 0,
            'f_046': 0, 'f_047': 0, 'f_048': 0, 'f_049': 0, 'f_050': 0, 'f_051': 0, 'f_052': 0, 'f_053': 0, 'f_054': 0,
            'f_055': 0, 'f_056': 0, 'f_057': 0, 'f_058': 0, 'f_059': 0, 'f_060': 0, 'f_061': 0, 'f_062': 0, 'f_063': 0,
            'f_064': 0, 'f_065': 0, 'f_066': 0, 'f_067': 0, 'f_068': 0, 'f_069': 0, 'f_070': 0, 'f_071': 0, 'f_072': 0,
            'f_073': 0, 'f_074': 0, 'f_075': 0, 'f_076': 0, 'f_077': 0, 'f_078': 0, 'f_079': 0, 'f_080': 0, 'f_081': 0,
            'f_082': 0, 'f_083': 0, 'f_084': 0, 'f_085': 0, 'f_086': 0, 'f_087': 0, 'f_088': 0, 'f_089': 0, 'f_090': 0,
            'f_091': 0, 'f_092': 0, 'f_093': 0, 'f_094': 0, 'f_095': 0, 'f_096': 0, 'f_097': 0, 'f_098': 0, 'f_099': 0,
            'f_100': 0, 'f_101': 0, 'f_102': 0, 'f_103': 0, 'f_104': 0, 'f_105': 0, 'f_106': 0, 'f_107': 0, 'f_108': 0,
            'f_109': 0, 'f_110': 0, 'f_111': 0, 'f_112': 0, 'f_113': 0, 'f_114': 0, 'f_115': 0, 'f_116': 0, 'f_117': 0,
            'f_118': 0, 'f_119': 0, 'f_120': 0, 'f_121': 0, 'f_122': 0, 'f_123': 0, 'f_124': 0, 'f_125': 0, 'f_126': 0,
            'f_127': 0, 'f_128': 0, 'f_129': 0, 'f_130': 0, 'f_131': 0, 'f_132': 0, 'f_133': 0, 'f_134': 0, 'f_135': 0,
            'f_136': 0, 'f_137': 0, 'f_138': 0, 'f_139': 0, 'f_140': 0, 'f_141': 0, 'f_142': 0, 'f_143': 0, 'f_144': 0,
            'f_145': 0, 'f_146': 0, 'f_147': 0, 'f_148': 0, 'f_149': 0, 'f_150': 0, 'f_151': 0, 'f_152': 0, 'f_153': 0,
            'f_154': 0, 'f_155': 0, 'f_156': 0, 'f_157': 0, 'f_158': 0, 'f_159': 0, 'f_160': 0, 'f_161': 0, 'f_162': 0,
            'f_163': 0, 'f_164': 0, 'f_165': 0, 'f_166': 0, 'f_167': 0, 'f_168': 0, 'f_169': 0, 'f_170': 0, 'f_171': 0,
            'f_172': 0, 'f_173': 0, 'f_174': 0, 'f_175': 0, 'f_176': 0, 'f_177': 0, 'f_178': 0, 'f_179': 0, 'f_180': 0,
            'f_181': 0, 'f_182': 0, 'f_183': 0, 'f_184': 0, 'f_185': 0, 'f_186': 0, 'f_187': 0, 'f_188': 0, 'f_189': 0,
            'f_190': 0, 'f_191': 0, 'f_192': 0, 'f_193': 0, 'f_194': 0, 'f_195': 0, 'f_196': 0, 'f_197': 0, 'f_198': 0,
            'f_199': 0, 'f_200': 0, 'f_201': 0, 'f_202': 0, 'f_203': 0, 'f_204': 0, 'f_205': 0, 'f_206': 0, 'f_207': 0,
            'f_208': 0, 'f_209': 0, 'f_210': 0, 'f_211': 0, 'f_212': 0, 'f_213': 0, 'f_214': 0, 'f_215': 0, 'f_216': 0,
            'f_217': 0, 'f_218': 0, 'f_219': 0, 'f_220': 0,

            's_001': 0, 's_002': 0, 's_003': 0, 's_004': 0, 's_005': 0, 's_006': 0, 's_007': 0, 's_008': 0, 's_009': 0,
            's_010': 0, 's_011': 0, 's_012': 0, 's_013': 0, 's_014': 0, 's_015': 0, 's_016': 0, 's_017': 0, 's_018': 0,
            's_019': 0, 's_020': 0, 's_021': 0, 's_022': 0, 's_023': 0, 's_024': 0, 's_025': 0, 's_026': 0, 's_027': 0,
            's_028': 0, 's_029': 0, 's_030': 0, 's_031': 0, 's_032': 0, 's_033': 0, 's_034': 0, 's_035': 0, 's_036': 0,
            's_037': 0, 's_038': 0, 's_039': 0, 's_040': 0, 's_041': 0, 's_042': 0, 's_043': 0, 's_044': 0, 's_045': 0,
            's_046': 0, 's_047': 0, 's_048': 0, 's_049': 0, 's_050': 0, 's_051': 0, 's_052': 0, 's_053': 0, 's_054': 0,
            's_055': 0, 's_056': 0, 's_057': 0, 's_058': 0, 's_059': 0, 's_060': 0, 's_061': 0, 's_062': 0, 's_063': 0,
            's_064': 0, 's_065': 0, 's_066': 0, 's_067': 0, 's_068': 0, 's_069': 0, 's_070': 0, 's_071': 0, 's_072': 0,
            's_073': 0, 's_074': 0, 's_075': 0, 's_076': 0, 's_077': 0, 's_078': 0, 's_079': 0, 's_080': 0, 's_081': 0,
            's_082': 0, 's_083': 0, 's_084': 0, 's_085': 0, 's_086': 0, 's_087': 0, 's_088': 0, 's_089': 0, 's_090': 0,
            's_091': 0, 's_092': 0, 's_093': 0, 's_094': 0, 's_095': 0, 's_096': 0, 's_097': 0, 's_098': 0, 's_099': 0,
            's_100': 0, 's_101': 0, 's_102': 0, 's_103': 0, 's_104': 0, 's_105': 0, 's_106': 0, 's_107': 0, 's_108': 0,
            's_109': 0, 's_110': 0, 's_111': 0, 's_112': 0, 's_113': 0, 's_114': 0, 's_115': 0, 's_116': 0, 's_117': 0,
            's_118': 0, 's_119': 0, 's_120': 0, 's_121': 0, 's_122': 0, 's_123': 0, 's_124': 0, 's_125': 0, 's_126': 0,
            's_127': 0, 's_128': 0, 's_129': 0, 's_130': 0,

            't_001': 0, 't_002': 0, 't_003': 0, 't_004': 0, 't_005': 0, 't_006': 0, 't_007': 0, 't_008': 0, 't_009': 0,
            't_010': 0, 't_011': 0, 't_012': 0, 't_013': 0, 't_014': 0, 't_015': 0, 't_016': 0, 't_017': 0, 't_018': 0,
            't_019': 0, 't_020': 0, 't_021': 0, 't_022': 0, 't_023': 0, 't_024': 0, 't_025': 0, 't_026': 0, 't_027': 0,
            't_028': 0, 't_029': 0, 't_030': 0, 't_031': 0, 't_032': 0, 't_033': 0, 't_034': 0, 't_035': 0, 't_036': 0,
            't_037': 0, 't_038': 0, 't_039': 0, 't_040': 0, 't_041': 0, 't_042': 0, 't_043': 0, 't_044': 0, 't_045': 0,
            't_046': 0, 't_047': 0, 't_048': 0, 't_049': 0, 't_050': 0, 't_051': 0, 't_052': 0, 't_053': 0, 't_054': 0,
            't_055': 0, 't_056': 0, 't_057': 0, 't_058': 0, 't_059': 0, 't_060': 0, 't_061': 0, 't_062': 0, 't_063': 0,
            't_064': 0, 't_065': 0, 't_066': 0, 't_067': 0, 't_068': 0, 't_069': 0, 't_070': 0, 't_071': 0, 't_072': 0,
            't_073': 0, 't_074': 0,
        }
        self.f_order_group_function = \
            [
                f_001, f_002, f_003, f_004, f_005, f_006, f_007, f_008, f_009, f_010, f_011, f_012, f_013, f_014, f_015,
                f_016, f_017, f_018, f_019, f_020, f_021, f_022, f_023, f_024, f_025, f_026, f_027, f_028, f_029, f_030,
                f_031, f_032, f_033, f_034, f_035, f_036, f_037, f_038, f_039, f_040, f_041, f_042, f_043, f_044, f_045,
                f_046, f_047, f_048, f_049, f_050, f_051, f_052, f_053, f_054, f_055, f_056, f_057, f_058, f_059, f_060,
                f_061, f_062, f_063, f_064, f_065, f_066, f_067, f_068, f_069, f_070, f_071, f_072, f_073, f_074, f_075,
                f_076, f_077, f_078, f_079, f_080, f_081, f_082, f_083, f_084, f_085, f_086, f_087, f_088, f_089, f_090,
                f_091, f_092, f_093, f_094, f_095, f_096, f_097, f_098, f_099, f_100, f_101, f_102, f_103, f_104, f_105,
                f_106, f_107, f_108, f_109, f_110, f_111, f_112, f_113, f_114, f_115, f_116, f_117, f_118, f_119, f_120,
                f_121, f_122, f_123, f_124, f_125, f_126, f_127, f_128, f_129, f_130, f_131, f_132, f_133, f_134, f_135,
                f_136, f_137, f_138, f_139, f_140, f_141, f_142, f_143, f_144, f_145, f_146, f_147, f_148, f_149, f_150,
                f_151, f_152, f_153, f_154, f_155, f_156, f_157, f_158, f_159, f_160, f_161, f_162, f_163, f_164, f_165,
                f_166, f_167, f_168, f_169, f_170, f_171, f_172, f_173, f_174, f_175, f_176, f_177, f_178, f_179, f_180,
                f_181, f_182, f_183, f_184, f_185, f_186, f_187, f_188, f_189, f_190, f_191, f_192, f_193, f_194, f_195,
                f_196, f_197, f_198, f_199, f_200, f_201, f_202, f_203, f_204, f_205, f_206, f_207, f_208, f_209, f_210,
                f_211, f_212, f_213, f_214, f_215, f_216, f_217, f_218, f_219, f_220,
            ]
        self.s_order_group_function = \
            [
                s_001, s_002, s_003, s_004, s_005, s_006, s_007, s_008, s_009, s_010, s_011, s_012, s_013, s_014, s_015,
                s_016, s_017, s_018, s_019, s_020, s_021, s_022, s_023, s_024, s_025, s_026, s_027, s_028, s_029, s_030,
                s_031, s_032, s_033, s_034, s_035, s_036, s_037, s_038, s_039, s_040, s_041, s_042, s_043, s_044, s_045,
                s_046, s_047, s_048, s_049, s_050, s_051, s_052, s_053, s_054, s_055, s_056, s_057, s_058, s_059, s_060,
                s_061, s_062, s_063, s_064, s_065, s_066, s_067, s_068, s_069, s_070, s_071, s_072, s_073, s_074, s_075,
                s_076, s_077, s_078, s_079, s_080, s_081, s_082, s_083, s_084, s_085, s_086, s_087, s_088, s_089, s_090,
                s_091, s_092, s_093, s_094, s_095, s_096, s_097, s_098, s_099, s_100, s_101, s_102, s_103, s_104, s_105,
                s_106, s_107, s_108, s_109, s_110, s_111, s_112, s_113, s_114, s_115, s_116, s_117, s_118, s_119, s_120,
                s_121, s_122, s_123, s_124, s_125, s_126, s_127, s_128, s_129, s_130,
            ]
        self.t_order_group_function = \
            [
                t_001, t_002, t_003, t_004, t_005, t_006, t_007, t_008, t_009, t_010, t_011, t_012, t_013, t_014, t_015,
                t_016, t_017, t_018, t_019, t_020, t_021, t_022, t_023, t_024, t_025, t_026, t_027, t_028, t_029, t_030,
                t_031, t_032, t_033, t_034, t_035, t_036, t_037, t_038, t_039, t_040, t_041, t_042, t_043, t_044, t_045,
                t_046, t_047, t_048, t_049, t_050, t_051, t_052, t_053, t_054, t_055, t_056, t_057, t_058, t_059, t_060,
                t_061, t_062, t_063, t_064, t_065, t_066, t_067, t_068, t_069, t_070, t_071, t_072, t_073, t_074,
            ]
        self.f_order_group_function_order, self.s_order_group_function_order, self.t_order_group_function_order = self.loader.load_group_order()

    @property
    def fingerprint_version(self):
        """The selected rule set, fixed for the lifetime of this counter."""
        return self._fingerprint_version

    def count_a_mol(self, mol, clear_mode=False, add_note=False, add_smiles=False, raise_on_error=False,
                    *, strict=False):
        """
        Counting number of different groups of a molecule.
        :param mol: instance of rdkit.Chem.rdchem.Mol or SMILES str which will be converter to rdkit.Chem.rdchem.Mol automatically.
        :param clear_mode: bool. If set to True, The dictionary that stores the results will only retain groups with a count that is not zero. Default=False.
        :param add_note: bool. If set to True, a note(SMILES of current molecule) will be added to the dictionary that stores the results, i.e. {note: SMILES}. Default=False.
        :param add_smiles: bool. If set to True, The SMILES of current molecule will be added to the dictionary that stores the results, i.e. {smiles: SMILES}. Default=False.
        :param raise_on_error: if True, re-raise expected input errors instead of returning zero counts.
        :param strict: require a single connected molecule and complete first-order coverage.
        :return: Dict. A dictionary that stores the results.
        """
        init_smi = mol
        try:
            mol = ensure_mol(mol)
            if strict and len(Chem.GetMolFrags(mol)) != 1:
                raise InvalidSmilesError("Expected one connected molecule.")
            if self.fingerprint_version != "legacy":
                mol = Chem.RemoveHs(mol)
            self.result = self.init_result.copy()
            if add_note:
                # self.result['note'] = ''
                self.result['note'] = Chem.MolToSmiles(mol)
            if add_smiles:
                self.result['smiles'] = Chem.MolToSmiles(mol)
            self.count_1st_order_groups(mol=mol, add_note=add_note, strict=strict)
            self.count_2nd_order_groups(mol=mol)
            self.count_3rd_order_groups(mol=mol)
            if clear_mode:
                # 清爽模式,不显示没有统计到的基团
                self.result = {k: v for k, v in self.result.items() if v}
            return self.result
        except (InvalidSmilesError, TypeError) as exc:
            if raise_on_error or strict:
                raise
            logger.warning("Failed to count groups for %r: %s", init_smi, exc)
            return self.init_result.copy()

    def count_record(self, smiles, *, clear_mode=False, add_smiles=False, add_note=False,
                     strict=None, continue_on_error=True):
        """Keep rejected rows identifiable; never turn invalid records into zero vectors."""
        if strict is None:
            strict = self.fingerprint_version == "current"
        try:
            if not isinstance(smiles, str):
                raise InvalidSmilesError("Expected a SMILES string.")
            return self.count_a_mol(smiles, clear_mode=clear_mode, add_note=add_note, add_smiles=add_smiles,
                                    raise_on_error=True, strict=strict)
        except InvalidSmilesError as exc:
            if not continue_on_error:
                raise
            record = {} if clear_mode else dict.fromkeys(self.init_result)
            if add_smiles:
                record["smiles"] = smiles if isinstance(smiles, str) else None
            record["error"] = str(exc)
            return record

    def count_mols(self, smiles_file_path, count_result_file_path='count_result.csv',
                   add_note=False, add_smiles=False, verbose=True, continue_on_error=True, *, strict=None):
        """
        Counting number of different groups of a batch of molecules.
        :param smiles_file_path: str. Path of the file(.txt, .xlsx, .csv) in which saved SMILES of molecules.
        :param count_result_file_path: str. path of result file. Default='count_result.csv'.
        :param add_note: bool. If set to True, a note(SMILES of current molecule) will be added to the dictionary that stores the results, i.e. {note: SMILES}. Default=False.
        :param add_smiles: bool. If set to True, The SMILES of current molecule will be added to the dictionary that stores the results, i.e. {smiles: SMILES}. Default=False.
        :param verbose: if True, print progress messages and progress bars. Set False for programmatic or GUI use.
        :param continue_on_error: keep failed rows with an error, or raise before writing.
        :param strict: require full coverage and one component (default for current rules).
        :return: pandas Dataframe. A dictionary that stores the results.
        """
        _report_progress('reading the input file...', verbose)
        try:
            smiles_iterator = load_smiles_file(smiles_file_path, preserve_missing=True)
        except ValueError as exc:
            raise NotImplementedError(
                'ERROR: The file type cannot be read, use the.txt/.xlsx/.csv file as the input file.') from exc

        mol_number = len(smiles_iterator)
        _report_progress('Done, totally detected {} molecules, start counting...'.format(mol_number), verbose)
        count_result_dict_list = []
        for i in tqdm(smiles_iterator, disable=not verbose):
            count_result_dict_list.append(
                self.count_record(
                    i,
                    add_note=add_note,
                    add_smiles=add_smiles,
                    strict=strict,
                    continue_on_error=continue_on_error,
                )
            )
        _report_progress('Done!', verbose)
        return self._write_counts(count_result_dict_list, count_result_file_path, verbose)

    def count_mols_mpi(self, smiles_file_path, count_result_file_path='count_result.csv',
                       add_note=False, add_smiles=False, n_jobs=1, batch_size='auto', verbose=True,
                       continue_on_error=True, *, strict=None):
        """
        Counting number of different groups of a batch of molecules with MPI acceleration.
        :param smiles_file_path: str. Path of the file(.txt, .xlsx, .csv) in which saved SMILES of molecules.
        :param count_result_file_path: str. path of result file. Default='count_result.csv'.
        :param add_note: bool. If set to True, a note(SMILES of current molecule) will be added to the dictionary that stores the results, i.e. {note: SMILES}. Default=False.
        :param add_smiles: bool. If set to True, The SMILES of current molecule will be added to the dictionary that stores the results, i.e. {smiles: SMILES}. Default=False.
        :param n_jobs: int. number of CPU cores you want to use when counting groups.
        :param batch_size: int or str. Number of tasks per CPU core you want to use when counting groups. Default='auto'.
        :param verbose: if True, print progress messages. Set False for programmatic or GUI use.
        :param continue_on_error: keep failed rows with an error, or raise before writing.
        :param strict: require full coverage and one component (default for current rules).
        :return: pandas Dataframe. A dictionary that stores the results.
        """
        _report_progress('reading the input file...', verbose)
        try:
            smiles_iterator = load_smiles_file(smiles_file_path, preserve_missing=True)
        except ValueError as exc:
            raise NotImplementedError(
                'ERROR: The file type cannot be read, use the.txt/.xlsx/.csv file as the input file.') from exc

        mol_number = len(smiles_iterator)
        _report_progress('Done, totally detected {} molecules, start counting...'.format(mol_number), verbose)
        task = [
            delayed(self.count_record)(
                i,
                add_note=add_note,
                add_smiles=add_smiles,
                strict=strict,
                continue_on_error=continue_on_error,
            )
            for i in smiles_iterator
        ]
        count_result_dict_list = Parallel(n_jobs=n_jobs, batch_size=batch_size)(task)
        _report_progress('Done!', verbose)
        return self._write_counts(count_result_dict_list, count_result_file_path, verbose)

    def _write_counts(self, records, count_result_file_path, verbose):
        _report_progress('writing to csv...', verbose)
        result = pd.DataFrame(records)
        if "error" in result:
            result = result.astype({key: "Int64" for key in self.init_result})
        output_path = Path(count_result_file_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index_label='index')
        _report_progress('Done!', verbose)
        return result

    def count_mols_parallel(self, *args, **kwargs):
        """
        Counting number of different groups of a batch of molecules with joblib parallelism.

        This is the preferred name for new code. It calls count_mols_mpi()
        for backward compatibility with the original API.
        """
        return self.count_mols_mpi(*args, **kwargs)

    def get_group_fingerprint(self, mol, *, strict=None):
        """
        Getting group style fingerprint of a molecule. In fact, this method just call Counter.count_a_mol() and convert its result to a list.
        If users want to get fingerprint of a batch of molecules, they can use Counter.count_mols() or Counter.count_mols_mpi().
        :param mol: instance of rdkit.Chem.rdchem.Mol or SMILES str which will be converter to rdkit.Chem.rdchem.Mol automatically.
        :param strict: reject invalid, disconnected and incomplete inputs. Defaults to True for current,
            False for legacy (3.0.0 replay). Explicit False preserves the low-level fallback.
        :return: list. e.g. [1,2,0,0,.....]
        """
        if strict is None:
            strict = self.fingerprint_version == "current"
        count_result = self.count_a_mol(mol=mol, strict=strict)
        return list(count_result.values())

    def matched_atoms(self, mol):
        """Return accepted atom sets by group, indexed on the molecule used for counting."""
        self._matched_atoms = {}
        try:
            self.count_a_mol(mol, raise_on_error=True)
            return self._matched_atoms
        finally:
            self._matched_atoms = None

    def _accept(self, group, atoms):
        self.result[group] += 1
        if self._matched_atoms is not None:
            self._matched_atoms.setdefault(group, []).append(tuple(sorted(atoms)))

    def count_1st_order_groups(self, mol, add_note=False, *, strict=False):
        """
        counting number of 1st order groups. In general, users do not need to use this method since this method will be called when Counter.count_a_mol, Counter.count_mols, Counter.count_mols_mpi are called.
        """
        atoms_index = set([i for i in range(len(mol.GetAtoms()))])  # 所有原子序号的集合
        used_atoms_index = set()
        for function_index in self.f_order_group_function_order:
            function = self.f_order_group_function[function_index]
            _, tuple_of_match_tuples = function(mol)
            for matched_index in tuple_of_match_tuples:
                if used_atoms_index.intersection(matched_index) == set():
                    used_atoms_index = used_atoms_index.union(matched_index)
                    self._accept(function.__name__, matched_index)
            if used_atoms_index == atoms_index:
                # early stop 统计第一顺序基团时，当所有原子都被使用后提前停止
                break

        if used_atoms_index != atoms_index or self.result['f_218']:
            if strict:
                reason = "Unassigned first-order atoms (f_218)." if self.result["f_218"] else "Incomplete first-order coverage."
                raise InvalidSmilesError(reason)
            warning = 'WARNING: Unassigned atoms (f_218) in {}.'.format(Chem.MolToSmiles(mol))
            logger.warning(warning)
            if add_note:
                if self.result.get('note', 0):
                    self.result['note'] += '\t'
                    self.result['note'] += warning
                else:
                    self.result['note'] = warning
        return None

    def _count_higher_order_groups(self, mol, functions, order):
        if self.fingerprint_version == "legacy":
            # 3.0.0 never removed earlier matches when a larger one arrived.
            accepted = []
            for index in order:
                function = functions[index]
                _, matches = function(mol)
                for match in matches:
                    atoms = frozenset(match)
                    if not any(atoms <= used for used in accepted):
                        accepted.append(atoms)
                        self._accept(function.__name__, atoms)
            return

        # MG groups may partially overlap. Keep maximal atom sets, using
        # workbook priority only to break ties between identical matches.
        candidates = {}
        for index in order:
            function = functions[index]
            _, matches = function(mol)
            for match in matches:
                candidates.setdefault(frozenset(match), function.__name__)

        accepted = []
        for atoms in sorted(candidates, key=len, reverse=True):
            if not any(atoms < used for used in accepted):
                accepted.append(atoms)
                self._accept(candidates[atoms], atoms)

    def count_2nd_order_groups(self, mol):
        """Count nonredundant second-order fragments."""
        self._count_higher_order_groups(mol, self.s_order_group_function, self.s_order_group_function_order)

    def count_3rd_order_groups(self, mol):
        """Count nonredundant third-order fragments."""
        self._count_higher_order_groups(mol, self.t_order_group_function, self.t_order_group_function_order)


# if __name__ == '__main__':
#     print('debug gp_counter.py ...')
#     import time
#
#     t1 = time.time()
#     # m = Chem.MolFromSmiles('Cc1ncc[nH]1')
#     c = Counter()
#     # result = c.count_a_mol(m, clear_mode=True)
#     # print(result)
#     #
#     # print(c.get_group_fingerprint(m))
# #
# #     # c.count_mols_mpi(smiles_file_path=os.path.join('gp_3x_test_mol', 'SMILES.txt'), count_result_file_path='count_result.csv', add_note=True,
# #     #                  n_jobs=4, batch_size='auto')
# #     #
# #     #
# #     # t2 = time.time()
# #     # print(t2 - t1)
# #     print(os.path.exists(r'C:\Users\tjulrc\Desktop\Groupy_test\groupy\gp_3x_internal_data\group_order.xlsx'))
