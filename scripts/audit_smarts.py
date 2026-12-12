"""Run MG structural examples. Use python -m scripts.audit_smarts from the repository root."""

import argparse
import csv
from collections import Counter as Tally
from pathlib import Path
from unittest.mock import patch

from rdkit import Chem

from groupy import matching
from groupy.gp_counter import Counter


CASES = Path(__file__).resolve().parents[1] / "tests" / "data" / "mg_groups.tsv"
TABLES = {"f": "S2/S5", "s": "S3/S6", "t": "S4/S7"}


def load_cases():
    with CASES.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _trace_queries(function, molecule):
    # Some rules build a variable-length chain or delegate to a helper.
    # Trace only the isolated rule, not the other 423 calls made by Counter.
    compile_query = matching.query
    queries = []

    def trace(smarts):
        query = compile_query(smarts)
        if query is None:
            raise ValueError(f"{function.__name__}: invalid SMARTS {smarts!r}")
        if molecule.HasSubstructMatch(query):
            queries.append(smarts)
        return query

    with patch.object(matching, "query", trace):
        result = function(molecule)
    return result, " | ".join(dict.fromkeys(queries))


def audit(*, trace=False):
    """Check the target slot on each example and all slots on reversed positive examples."""
    counter = Counter()
    cases = load_cases()
    expected = [f"{p}_{i:03d}" for p, n in (("f", 220), ("s", 130), ("t", 74)) for i in range(1, n + 1)]
    if [row["group"] for row in cases] != expected or list(counter.init_result) != expected:
        raise ValueError("Fixture IDs and fingerprint slots must both follow the 220/130/74 MG order.")

    priorities = {}
    functions = {}
    for prefix in TABLES:
        rules = getattr(counter, f"{prefix}_order_group_function")
        order = getattr(counter, f"{prefix}_order_group_function_order")
        if sorted(order) != list(range(len(rules))):
            raise ValueError(f"Invalid {prefix} priority permutation")
        for rank, index in enumerate(order, 1):
            function = rules[index]
            functions[function.__name__] = function
            priorities[function.__name__] = rank

    counts = {}
    for row in cases:
        key = row["group"]
        function = functions[key]
        errors = []
        row["priority"] = priorities[key]
        if row["tables"] != TABLES[key[0]] or not row["definition"]:
            errors.append("missing definition or incorrect SI reference")
        if int(row["pos_raw"]) <= 0 or int(row["neg_count"]) != 0 or row["positive"] == row["negative"]:
            errors.append("expected a direct hit and a distinct negative with zero final count")
        for label, field in (("pos", "positive"), ("neg", "negative")):
            smiles = row[field]
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or not mol.GetNumAtoms():
                raise ValueError(f"{key}: invalid {field} SMILES {smiles!r}")
            if trace and label == "pos":
                (raw, matches), row["positive_smarts"] = _trace_queries(function, mol)
            else:
                raw, matches = function(mol)
            if raw != len(matches) or len({frozenset(m) for m in matches}) != raw:
                errors.append(f"{label}: inconsistent or duplicate atom sets")
            if smiles not in counts:
                counts[smiles] = counter.count_a_mol(mol, clear_mode=True, raise_on_error=True)
            assigned = counts[smiles].get(key, 0)
            if label == "pos":
                if key != "f_218" and counts[smiles].get("f_218"):
                    errors.append("positive example has unassigned atoms")
                other = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
                if counter.count_a_mol(other, clear_mode=True, raise_on_error=True) != counts[smiles]:
                    errors.append("fingerprint changes under reversed atom numbering")
            for suffix, actual in (("raw", raw), ("count", assigned)):
                name = f"{label}_{suffix}"
                row[f"actual_{name}"] = actual
                if int(row[name]) != actual:
                    errors.append(f"{name}: expected {row[name]}, got {actual}")
        row["errors"] = "; ".join(errors)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write TSV including the positive example's SMARTS.")
    args = parser.parse_args()
    if args.output and args.output.resolve() == CASES.resolve():
        parser.error("Do not overwrite the reference cases.")
    rows = list(audit(trace=bool(args.output)))
    if args.output:
        with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    failures = [row for row in rows if row["errors"]]
    for row in failures:
        print(f"{row['group']} {row['positive']} / {row['negative']}: {row['errors']}")
    print(f"{len(rows)} groups, {len(failures)} failures, "
          f"{sum(row['actual_pos_count'] > 0 for row in rows)} positive fingerprint slots.")
    print(dict(Tally(row["status"] for row in rows)))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
