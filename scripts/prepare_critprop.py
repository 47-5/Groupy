"""Convert the experimental means in CritProp v1.1.0 into Groupy validation CSV."""

import argparse
import ast
import csv
import hashlib
from io import TextIOWrapper
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

from rdkit import Chem

from groupy.chem import ensure_mol
from scripts.validate_properties import FIELDS

ARCHIVE_SHA256 = "14c1f8e20a7cbe41ab235f3ece98608b43936f591bc487c635a72443e9d65bd9"
MEMBER = "CritProp_v1.1.0/all_data/experimental_data/critprop_data_with_all_info_expt.csv"
COLUMNS = {
    "Tb mean (K)": "Tb/K",
    "Tc mean (K)": "Tc/K",
    "Pc mean (bar)": "Pc/bar",
    # CritProp reports vaporization at the normal boiling point, not at 298 K.
    "dHvap mean (kJ/mol)": "delta_Hvap_Tb/(kJ/mol)",
}


def category(mol):
    """Disjoint descriptive subsets, independent of MG group assignments."""
    atoms = list(mol.GetAtoms())
    elements = {a.GetAtomicNum() for a in atoms}
    if 6 not in elements:
        return "carbon-free"
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in atoms):
        return "other"
    if elements == {6}:
        if any(a.GetIsAromatic() for a in atoms):
            return "aromatic-hydrocarbon"
        if all(b.GetBondType() == Chem.BondType.SINGLE for b in mol.GetBonds()):
            return "cycloalkane" if mol.GetRingInfo().NumRings() else "alkane"
    if elements == {6, 8}:
        oxygens = [a for a in atoms if a.GetAtomicNum() == 8]
        if len(oxygens) == 1:
            oxygen = oxygens[0]
            neighbors = oxygen.GetNeighbors()
            if len(neighbors) == 1 and oxygen.GetBonds()[0].GetBondType() == Chem.BondType.DOUBLE:
                carbon = neighbors[0]
                if sum(a.GetAtomicNum() == 6 for a in carbon.GetNeighbors()) == 2:
                    return "ketone"
            if all(a.GetHybridization() == Chem.HybridizationType.SP3 for a in neighbors):
                if len(neighbors) == 1 and oxygen.GetTotalNumHs() == 1:
                    return "alcohol"
                if len(neighbors) == 2:
                    return "ether"
    return "other"


def measurements(stream):
    seen = set()
    for index, row in enumerate(csv.DictReader(stream, strict=True)):
        if not any(row[column] for column in COLUMNS):
            continue
        # Source rows 532 and 5184 have a repeated line and leading blank lines respectively.
        lines = {line.strip() for line in row["smiles"].splitlines() if line.strip()}
        if len(lines) != 1:
            raise ValueError(f"Record {index}: expected one SMILES.")
        smiles = lines.pop()
        if any(c.isspace() for c in smiles):
            raise ValueError(f"Record {index}: whitespace within SMILES.")
        mol = ensure_mol(smiles)
        identity = Chem.MolToSmiles(mol)
        if identity in seen:
            raise ValueError(f"Record {index}: duplicate molecule {identity}.")
        seen.add(identity)
        family = category(mol)
        for column, key in COLUMNS.items():
            if not row[column]:
                continue
            value = float(row[column])
            refs = ast.literal_eval(row[column.split()[0] + " all reference"])
            if not refs or any(ref.endswith("-est") for ref in refs):
                raise ValueError(f"Record {index}: missing or estimated source for {key}.")
            if not isfinite(value) or value <= 0:
                raise ValueError(f"Record {index}: invalid value for {key}.")
            source = f"10.5281/zenodo.8072892 record {index} refs {';'.join(refs)}"
            yield dict(smiles=smiles, property=key, value=value, source=source, category=family)


def read_archive(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the original CritProp_v1.1.0.zip from Zenodo record 8072892.")
        with ZipFile(file) as archive, archive.open(MEMBER) as member:
            with TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
                return list(measurements(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original CritProp_v1.1.0.zip")
    parser.add_argument("--output", required=True, type=Path, help="New validation CSV")
    args = parser.parse_args()
    try:
        rows = read_archive(args.archive)
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"{len(rows)} reference values for {len({r['smiles'] for r in rows})} molecules")


if __name__ == "__main__":
    main()
