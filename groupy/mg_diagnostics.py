"""Explain MG outputs without assigning a statistical confidence score."""

from rdkit import Chem


def structure_warning(mol):
    """These are review flags, not a classifier trained on the regression set."""
    flags = []
    if not any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()):
        flags.append("no carbon atoms")
    charge = Chem.GetFormalCharge(mol)
    if charge:
        flags.append(f"net charge {charge:+d}")
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        flags.append("unpaired electrons")
    if not flags:
        return ""
    return "Check MG applicability: " + ", ".join(flags) + ". Verify estimates against reference data."


class MGChecks:
    """Collect reasons as properties are evaluated, keyed by the actual output columns."""

    def __init__(self, warnings=None):
        self.domain_warning = ""
        self.property_notes = {}
        self.warnings = [] if warnings is None else warnings
        self.review = False

    def warn(self, column, message, *, review=False):
        self.warnings.append(message)
        self.review |= review
        if column in self.property_notes:
            message = self.property_notes[column] + "; " + message
        self.property_notes[column] = message

    def explain_derived(self, result, *, hydrocarbon, check_hydrocarbon):
        if result["density/(g/cm3)"] is None:
            self.property_notes["density/(g/cm3)"] = "Requires liquid molar volume (Vm)."

        if not hydrocarbon and check_hydrocarbon:
            reason = "Skipped by the hydrocarbon check."
        elif result["delta_Hf/(KJ/mol)"] is None:
            reason = "Requires enthalpy of formation (Hf)."
        elif result["delta_Hc/(KJ/mol)"] is None:
            reason = "Requires carbon atoms."
        elif not hydrocarbon:
            reason = "Hydrocarbon check disabled: these estimates assume a hydrocarbon."
            self.review = True
            self.warnings.append(reason)
        else:
            return
        for column in ("delta_Hc/(KJ/mol)", "mass_calorific_value_h/(MJ/kg)", "ISP"):
            self.property_notes[column] = reason

    def check_temperatures(self, result):
        # Compare reported values only. Never impute a missing transition.
        for low, high in (("Tm/K", "Tb/K"), ("Tb/K", "Tc/K")):
            if result[low] is not None and result[high] is not None and result[low] >= result[high]:
                message = f"Check temperature order: {low} >= {high}."
                self.warn(low, message, review=True)
                self.property_notes[high] = message

    def fields(self, result, requested):
        if "error" in result:
            status = "error"
        else:
            available = sum(result[key] is not None for key in requested)
            if not available:
                status = "unavailable"
            elif self.domain_warning or self.review:
                status = "review"
            elif available < len(requested):
                status = "partial"
            else:
                status = "no_flags"
        return {"prediction_status": status, "domain_warning": self.domain_warning,
                "property_notes": self.property_notes}
