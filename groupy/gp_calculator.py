import logging
from pathlib import Path
from rdkit import Chem
from math import log
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed

from groupy.chem import ensure_mol
from groupy.exceptions import InvalidSmilesError
from groupy.gc_properties import EXTENDED_COLUMNS, contribution_sum, extended_properties, missing_coefficients
from groupy.gp_loader import Loader
from groupy.gp_counter import Counter
from groupy.io import load_smiles_file, write_text_lines
from groupy.mg_diagnostics import MGChecks, structure_warning
from groupy.uncertainty import TB_INTERVAL_COLUMNS, TB_INTERVAL_UNAVAILABLE, available_tb_interval

logger = logging.getLogger(__name__)


def _report_progress(message, verbose):
    logger.info(message)
    if verbose:
        print(message)


def _temperature(counts, parameters, key):
    total = contribution_sum(counts, parameters, key)
    if total <= 1:
        return None
    return round(parameters[1][key + "0"] * log(total), 3)


_BASE_COLUMNS = {
    "Fp": "flash_point/K",
    "Tm": "Tm/K",
    "Tb": "Tb/K",
    "Tc": "Tc/K",
    "Pc": "Pc/bar",
    "Vc": "Vc/(cm3/mol)",
    "Gf": "delta_G/(KJ/mol)",
    "Hf": "delta_Hf/(KJ/mol)",
    "Hv": "delta_Hvap/(KJ/mol)",
    "Hfus": "delta_Hfus/(KJ/mol)",
    "Vm": "molar_volume/(cm3/mol)(default298K)",
}


def _failed_calculation_result(smiles, error, extended=False):
    result = {"smiles": smiles, "molar_mass": "?"}
    for key, column in _BASE_COLUMNS.items():
        result[column] = "?"
        if key == "Vc":
            result["density/(g/cm3)"] = "?"
    result.update({
        "delta_Hc/(KJ/mol)": "?",
        "mass_calorific_value_h/(MJ/kg)": "?",
        "ISP": "?",
    })
    if extended:
        result.update(dict.fromkeys(EXTENDED_COLUMNS.values(), "?"))
        result.update(dict.fromkeys(TB_INTERVAL_COLUMNS, "?"))
    result["note"] = "Calculation failed"
    result["error"] = error
    return result


class Calculator:
    """
    Calculate MG properties. Use calculate_a_mol for validated predictions:
    individual formula methods assume the caller has checked coefficient coverage.
    """
    def __init__(self):
        self.loader = Loader()
        self.counter = Counter()
        self.parameters_step_wise = self.loader.load_parameters(parameter_type='step_wise', split=False)
        self.parameters_simultaneous = self.loader.load_parameters(parameter_type='simultaneous', split=False)

    def __repr__(self):
        return 'A Class for calculating properties of given molecules based on the group contribution method'

    @staticmethod
    def Tm(group_number, parameters):
        """Melting point (K), or None for nonphysical model output."""
        return _temperature(group_number, parameters, "Tm")

    @staticmethod
    def Tb(group_number, parameters):
        """Normal boiling point (K), or None for nonphysical model output."""
        return _temperature(group_number, parameters, "Tb")

    @staticmethod
    def Tc(group_number, parameters):
        """Critical temperature (K), or None for nonphysical model output."""
        return _temperature(group_number, parameters, "Tc")

    @staticmethod
    def Pc(group_number, parameters):
        """Critical pressure (bar); the inverse square root must be positive."""
        denominator = contribution_sum(group_number, parameters, "Pc") + parameters[1]["Pc2"]
        if denominator <= 0:
            return None
        return round(parameters[1]["Pc1"] + denominator ** -2, 4)

    @staticmethod
    def Vc(group_number, parameters):
        """Critical volume (cm3/mol)."""
        return round(parameters[1]["Vc0"] + contribution_sum(group_number, parameters, "Vc"), 2)

    @staticmethod
    def delta_Gf(group_number, parameters):
        """Gibbs energy of formation (kJ/mol)."""
        return round(parameters[1]["Gf0"] + contribution_sum(group_number, parameters, "Gf"), 3)

    @staticmethod
    def delta_Hf(group_number, parameters):
        """Enthalpy of formation (kJ/mol)."""
        return round(parameters[1]["Hf0"] + contribution_sum(group_number, parameters, "Hf"), 3)

    @staticmethod
    def delta_Hv(group_number, parameters):
        """Enthalpy of vaporization at 298 K (kJ/mol)."""
        return round(parameters[1]["Hv0"] + contribution_sum(group_number, parameters, "Hv"), 3)

    @staticmethod
    def delta_Hfus(group_number, parameters):
        """Enthalpy of fusion (kJ/mol)."""
        return round(parameters[1]["Hfus0"] + contribution_sum(group_number, parameters, "Hfus"), 3)

    @staticmethod
    def flash_point(group_number, parameters):
        """Flash point (K)."""
        return round(parameters[1]["Fp0"] + contribution_sum(group_number, parameters, "Fp"), 3)

    @staticmethod
    def molar_volume(group_number, parameters):
        """Return the unrounded liquid molar volume in L/mol. Records use cm3/mol."""
        return parameters[1]["Vm0"] + contribution_sum(group_number, parameters, "Vm")

    @staticmethod
    def density(molar_mass, Vm):
        """Density (g/cm3) from mass in g/mol and volume in L/mol."""
        return round(molar_mass / (1000 * Vm), 3)

    @staticmethod
    def delta_Hc(C_number, H_number, delta_Hf):
        """
        Calculating the enthalpy of combustion. When user call Calculator.calculate_a_mol(), this method will be called automatically if the molecule is a hydrocarbon compound.
        In general, users do not need to call this function themselves.
        Attention: This function was written with only hydrocarbons in mind, and the result of this function must be wrong when the molecule contains other heteroatoms (such as F, Cl, S...). When Calculator.calculate_a_mol() is called, Calculator.calculate_a_mol() will determine if the molecule to be calculated is a hydrocarbon molecule, and if not, it will automatically return None
        :param C_number: number of different groups in a given molecule.
        :param H_number: parameters used in group contribution method.
        :param delta_Hf: Enthalpy of formation.
        In general, users can use output of Calculator.delta_Hf().
        :return: float
        """
        delta_Hc = -(-395.51 * C_number - 241.83 * H_number / 2 - delta_Hf)
        return round(delta_Hc, 3)

    @staticmethod
    def q(delta_Hc, molar_mass):
        """
        Calculating the heat value. When user call Calculator.calculate_a_mol(), this method will be called automatically if the molecule is a hydrocarbon compound.
        In general, users do not need to call this function themselves.
        :param delta_Hc: enthalpy of combustion.
        :param molar_mass: molar mass.
        :return: float
        """
        return round(delta_Hc / molar_mass, 3)

    @staticmethod
    def isp(C_number, H_number, q):
        """
        Calculating the Specific impulse(isp). When user call Calculator.calculate_a_mol(), this method will be called automatically if the molecule is a hydrocarbon compound.
        In general, users do not need to call this function themselves.
        Attention: This function was written with only hydrocarbons in mind, and the result of this function must be wrong when the molecule contains other heteroatoms (such as F, Cl, S...). When Calculator.calculate_a_mol() is called, Calculator.calculate_a_mol() will determine if the molecule to be calculated is a hydrocarbon molecule, and if not, it will automatically return None
        :param C_number: number of different groups in a given molecule.
        :param H_number: parameters used in group contribution method.
        :param q: heat value.
        In general, users can use output of Calculator.q() if the molecule is a hydrocarbon compound.
        :return: float
        """
        H_C_ratio = H_number / C_number
        parameter = q * (11.91 + H_C_ratio) / (43.66 + 8.936 * H_C_ratio)
        if parameter < 0:  # todo这是无意中发现的错误，可能是因为算的不是碳氢分子（确实目前发现的出现错误的是含F原子的分子）
            parameter = 0
        isp = (2 * 0.556 * parameter) ** 0.5 / 9.8 * 1000
        return round(isp, 3)

    def C_number(self, mol):
        """
        Counting number of C atoms in a molecule.
        :param mol: instance of rdkit.Chem.rdchem.Mol.
        :return: int
        """
        C_atoms = [i for i in mol.GetAtoms() if i.GetAtomicNum() == 6]
        return len(C_atoms)

    @staticmethod
    def H_number(mol):
        """
        Counting number of H atoms in a molecule.
        :param mol: instance of rdkit.Chem.rdchem.Mol.
        :return: int
        """
        H_atoms = [i for i in Chem.AddHs(mol).GetAtoms() if i.GetAtomicNum() == 1]
        return len(H_atoms)

    @staticmethod
    def smiles(mol):
        """
        return SMILES of a molecule.
        :param mol: instance of rdkit.Chem.rdchem.Mol.
        :return: str
        """
        return Chem.MolToSmiles(mol)

    @staticmethod
    def molar_mass(mol):
        """
        Calculating molar mass of a molecule.
        :param mol: instance of rdkit.Chem.rdchem.Mol.
        :return: float
        """
        molar_mass = 0.000
        atoms = Chem.AddHs(mol).GetAtoms()
        for i in atoms:
            molar_mass += i.GetMass()
        return molar_mass

    def is_hydrocarbon(self, mol):
        """
        Determine whether a molecule is a hydrocarbon compound
        :param mol: instance of rdkit.Chem.rdchem.Mol
        :return: bool
        """
        return self.C_number(mol) > 0 and all(atom.GetAtomicNum() in (1, 6) for atom in mol.GetAtoms())

    def calculate_a_mol(self, mol, parameter_type='step_wise', check_hydrocarbon=True, debug=False,
                        raise_on_error=False, *, extended=False, diagnostics=False):
        """
        Calculating properties of a molecule.
        :param mol: instance of rdkit.Chem.rdchem.Mol or SMILES str which will be converter to rdkit.Chem.rdchem.Mol automatically.
        :param debug: bool. If set to be True, Calculator will print the results of Counter on screen. Default=False
        :param check_hydrocarbon: bool. Since Calculator.delta_Hc() was designed for hydrocarbon, if set to True, Calculator will check whether the molecule is hydrocarbon.
        If the molecule is not hydrocarbon, Calculator will not calculate delta_Hc, q and ISP. If set to False, Calculator will calculate these properties no matter whether the molecule is hydrocarbon.
        Default=True.
        :param raise_on_error: if True, re-raise expected input/calculation errors instead of returning placeholders.
        :param extended: include additional MG properties from Tables 2 and S1.
        :param diagnostics: include review status and column-specific explanations.
        :return: dict like {'smiles': init_smi,
                    'molar_mass': value,
                    'flash_point/K': value,
                    'Tm/K': value, 'Tb/K': value, 'Tc/K': value,
                    'Pc/bar': value, 'Vc/(cm3/mol)': value,
                    'density/(g/cm3)': value,
                    'delta_G/(KJ/mol)': value,
                    'delta_Hf/(KJ/mol)': value,
                    'delta_Hvap/(KJ/mol)': value,
                    'delta_Hfus/(KJ/mol)': value,
                    'molar_volume/(cm3/mol)(default298K)': value,
                    'delta_Hc/(KJ/mol)': value,
                    'mass_calorific_value_h/(MJ/kg)': value,
                    'ISP': value,
                    'note': value}
        """
        init_smi = mol
        if parameter_type not in ['step_wise', 'simultaneous']:
            raise ValueError('parameter_type must be "step_wise" or "simultaneous".')

        checks = MGChecks()
        requested = list(_BASE_COLUMNS.values())
        try:
            mol = ensure_mol(mol)
            checks.domain_warning = structure_warning(mol)
            counts = self.counter.count_a_mol(mol, clear_mode=True, strict=True)
            if debug:
                print(counts)
            parameters = (self.parameters_step_wise if parameter_type == "step_wise"
                          else self.parameters_simultaneous)
            missing = missing_coefficients(counts, parameters, parameter_type, _BASE_COLUMNS)
            for key, groups in missing.items():
                checks.warn(_BASE_COLUMNS[key], f"Missing {key}: {','.join(groups)}")
            methods = {
                "Fp": self.flash_point, "Tm": self.Tm, "Tb": self.Tb, "Tc": self.Tc,
                "Pc": self.Pc, "Vc": self.Vc, "Gf": self.delta_Gf, "Hf": self.delta_Hf,
                "Hv": self.delta_Hv, "Hfus": self.delta_Hfus, "Vm": self.molar_volume,
            }
            values = {}
            for key, method in methods.items():
                if key in missing:
                    values[key] = None
                    continue
                value = method(counts, parameters)
                if value is None or (key in ("Vm", "Vc", "Fp") and value <= 0):
                    checks.warn(_BASE_COLUMNS[key], f"{key} outside model domain")
                    value = None
                values[key] = value

            smiles = self.smiles(mol)
            mass = self.molar_mass(mol)
            volume = values["Vm"]
            if volume is not None:
                values["Vm"] = round(1000 * volume, 3)
            result = {"smiles": smiles, "molar_mass": mass}
            for key, column in _BASE_COLUMNS.items():
                result[column] = values[key]
                if key == "Vc":
                    result["density/(g/cm3)"] = self.density(mass, volume) if volume is not None else None

            delta_Hc = q = isp = None
            hydrocarbon = self.is_hydrocarbon(mol)
            if values["Hf"] is not None and (not check_hydrocarbon or hydrocarbon):
                carbon, hydrogen = self.C_number(mol), self.H_number(mol)
                if carbon:
                    delta_Hc = self.delta_Hc(carbon, hydrogen, values["Hf"])
                    q = self.q(delta_Hc, mass)
                    isp = self.isp(carbon, hydrogen, q)
            result.update({"delta_Hc/(KJ/mol)": delta_Hc, "mass_calorific_value_h/(MJ/kg)": q, "ISP": isp})
            checks.check_temperatures(result)
            checks.explain_derived(result, hydrocarbon=hydrocarbon, check_hydrocarbon=check_hydrocarbon)
            if extended:
                requested.extend(column for key, column in EXTENDED_COLUMNS.items()
                                 if key != "AiT" or parameter_type == "simultaneous")
                result.update(extended_properties(counts, parameters, parameter_type, checks))
                interval = available_tb_interval(counts, parameters, parameter_type, values["Tb"], checks.warnings)
                result.update(interval)
                if interval["Tb_standard_error/K"] is None:
                    for column in TB_INTERVAL_COLUMNS:
                        checks.property_notes[column] = TB_INTERVAL_UNAVAILABLE
            note = smiles if extended else smiles + " at 298K"
            result["note"] = "; ".join(filter(None, [note, checks.domain_warning, *checks.warnings]))
        except (InvalidSmilesError, TypeError, ValueError, KeyError, AttributeError, ArithmeticError) as exc:
            if raise_on_error:
                raise
            logger.warning("Failed to calculate properties for %r: %s", init_smi, exc)
            result = _failed_calculation_result(init_smi, str(exc), extended)
        if diagnostics:
            result.update(checks.fields(result, requested))
        return result

    def calculate_mols(self, smiles_file_path, properties_file_path='gp_3x_result.csv',
                       check_hydrocarbon=True, parameter_type='step_wise',
                       error_file_path=None, verbose=True, continue_on_error=True, *, extended=False):
        """
        Calculating properties of a batch of molecules.
        :param smiles_file_path: path of the file(.txt, .xlsx, .csv) in which saved SMILES.
        :param properties_file_path: path of result file. default: 'gp_3x_result.csv'
        :param check_hydrocarbon: bool. Since Calculator.delta_Hc() was designed for hydrocarbon, if set to True, Calculator will check whether the molecule is hydrocarbon.
        If the molecule is not hydrocarbon, Calculator will not calculate delta_Hc, q and ISP. If set to False, Calculator will calculate these properties no matter whether the molecule is hydrocarbon.
        Default=True.
        :param error_file_path: optional path for writing SMILES strings that failed during batch calculation.
        :param verbose: if True, print progress messages and progress bars. Set False for programmatic or GUI use.
        :param continue_on_error: if True, keep legacy batch behavior and write placeholder rows for failed SMILES.
        :return: instance of pandas.DataFrame
        """
        _report_progress('reading input file...', verbose)
        try:
            smiles_iterator = load_smiles_file(smiles_file_path)
        except ValueError:
            logger.warning('Unable to read SMILES input file %s; expected .txt, .xlsx, or .csv.', smiles_file_path)
            if verbose:
                print('无法识别的文件类型，请以.txt/.xlsx/.csv类型的文件作为输入。')
            return None
        mol_number = len(smiles_iterator)
        _report_progress(
            'reading completed，A total of {} molecules detected, start calculating properties...'.format(mol_number),
            verbose,
        )
        _report_progress('start calculating...', verbose)
        properties_dict_list = []
        error_smi = []
        for i in tqdm(smiles_iterator, disable=not verbose):
            result = self.calculate_a_mol(
                i,
                check_hydrocarbon=check_hydrocarbon,
                parameter_type=parameter_type,
                raise_on_error=not continue_on_error,
                extended=extended,
            )
            properties_dict_list.append(result)
            if result.get('error'):
                error_smi.append(i)
        _report_progress('calculation completed!', verbose)
        _report_progress('start to export result to {} ...'.format(properties_file_path), verbose)
        result = pd.DataFrame(properties_dict_list)
        output_path = Path(properties_file_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index_label='index')
        if error_file_path is not None:
            write_text_lines(error_smi, error_file_path)
        _report_progress('Done!', verbose)
        return result

    def calculate_mols_mpi(self, smiles_file_path, properties_file_path='gp_3x_result_mpi.csv',
                           check_hydrocarbon=True, parameter_type='step_wise',
                           n_jobs=1, batch_size='auto', verbose=True, continue_on_error=True, *, extended=False):
        """
        Calculating properties of a batch of molecules with MPI acceleration.
        :param smiles_file_path: path of the file(.txt, .xlsx, .csv) in which saved SMILES.
        :param properties_file_path: path of result file. default: 'gp_3x_result.csv'
        :param check_hydrocarbon: bool. Since Calculator.delta_Hc() was designed for hydrocarbon, if set to True, Calculator will check whether the molecule is hydrocarbon.
        If the molecule is not hydrocarbon, Calculator will not calculate delta_Hc, q and ISP. If set to False, Calculator will calculate these properties no matter whether the molecule is hydrocarbon.
        Default=True.
        :param n_jobs: int. Number of cores. Default=1
        :param batch_size: int. Task number per core. default='auto'
        :param verbose: if True, print progress messages. Set False for programmatic or GUI use.
        :param continue_on_error: if True, keep legacy batch behavior and write placeholder rows for failed SMILES.
        :return: instance of pandas.DataFrame
        """
        _report_progress('reading input file...', verbose)
        try:
            smiles_iterator = load_smiles_file(smiles_file_path)
        except ValueError:
            logger.warning('Unable to read SMILES input file %s; expected .txt, .xlsx, or .csv.', smiles_file_path)
            if verbose:
                print('无法识别的文件类型，请以.txt/.xlsx/.csv类型的文件作为输入。')
            return None
        mol_number = len(smiles_iterator)
        _report_progress(
            'reading completed，A total of {} molecules detected, start calculating properties...'.format(mol_number),
            verbose,
        )
        _report_progress('start calculating...', verbose)
        task = [
            delayed(self.calculate_a_mol)(
                i,
                parameter_type=parameter_type,
                check_hydrocarbon=check_hydrocarbon,
                raise_on_error=not continue_on_error,
                extended=extended,
            )
            for i in smiles_iterator
        ]
        properties_dict_list = Parallel(n_jobs=n_jobs, batch_size=batch_size)(task)
        _report_progress('calculation completed!', verbose)
        _report_progress('start to export result to {} ...'.format(properties_file_path), verbose)
        result = pd.DataFrame(properties_dict_list)
        output_path = Path(properties_file_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index_label='index')
        _report_progress('Done!', verbose)
        return result

    def calculate_mols_parallel(self, *args, **kwargs):
        """
        Calculating properties of a batch of molecules with joblib parallelism.

        This is the preferred name for new code. It calls calculate_mols_mpi()
        for backward compatibility with the original API.
        """
        return self.calculate_mols_mpi(*args, **kwargs)


# if __name__ == '__main__':
#     import time
#     t1 = time.time()
#     c = Calculator()
#     c.calculate_mols_mpi(smiles_file_path='../gp_3x_test_mol/SMILES.txt', n_jobs=4, check_hydrocarbon=False)
#     t2 = time.time()
#     print(t2 - t1)
