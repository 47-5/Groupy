"""Compare the two MG fits with user-supplied measurements, without dropping failures."""

import argparse
import csv
import json
from collections import defaultdict
from math import fsum, isfinite, sqrt
from pathlib import Path

from groupy.api import predict_many_smiles
from groupy.gc_properties import EXTENDED_COLUMNS
from groupy.gp_calculator import _BASE_COLUMNS

FIELDS = ("smiles", "property", "value", "source", "category")
PROPERTIES = {*_BASE_COLUMNS.values(), *EXTENDED_COLUMNS.values(), "density/(g/cm3)"}


def read_measurements(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"Required CSV columns: {', '.join(FIELDS)}")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Duplicate CSV column name.")
        rows = []
        for record in reader:
            row = {field: (record[field] or "").strip() for field in FIELDS}
            if None in record or not all(row.values()):
                raise ValueError(f"Line {reader.line_num}: missing or extra values.")
            if row["property"] not in PROPERTIES:
                raise ValueError(f"Line {reader.line_num}: unknown property or unit: {row['property']}")
            try:
                row["value"] = float(row["value"])
                if not isfinite(row["value"]):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Line {reader.line_num}: expected a finite measurement.") from exc
            rows.append(row)
    if not rows:
        raise ValueError("No measurements.")
    return rows


def metrics(rows, *, paired=False):
    pairs = [(r["value"], r["prediction"]) for r in rows
             if r["prediction"] is not None and (not paired or r["paired"])]
    n = len(pairs)
    result = {"total": len(rows), "predicted": n, "coverage": n / len(rows),
              "mae": None, "rmse": None, "r2": None}
    if n:
        mean = fsum(y for y, _ in pairs) / n
        ss_total = fsum((y - mean) ** 2 for y, _ in pairs)
        ss_err = fsum((y - p) ** 2 for y, p in pairs)
        result["mae"] = fsum(abs(y - p) for y, p in pairs) / n
        result["rmse"] = sqrt(ss_err / n)
        if ss_total and any(y != pairs[0][0] for y, _ in pairs):
            result["r2"] = 1 - ss_err / ss_total
    return result


def evaluate(measurements):
    # Reuse predictions across properties but weight each supplied measurement once.
    inputs = list(dict.fromkeys(row["smiles"] for row in measurements))
    details = []
    groups = defaultdict(list)
    missing = set()
    for model in ("mg-stepwise", "mg-simultaneous"):
        predictions = predict_many_smiles(inputs, model=model, extended=True)
        lookup = dict(zip(inputs, predictions, strict=True))
        for i, row in enumerate(measurements):
            result = lookup[row["smiles"]]
            key = row["property"]
            value = result[key] if "error" not in result else None
            detail = dict(row, measurement_id=i, model_id=model, model_version=result["model_version"],
                          fingerprint_version=result["fingerprint_version"], prediction=value,
                          residual=None if value is None else value - row["value"])
            if value is None:
                missing.add(i)
                detail["reason"] = result.get("error") or result["note"]
            details.append(detail)
            for category in (None, row["category"]):
                groups[model, key, category].append(detail)

    # Restrict by measurement, not by SMILES: coverage can differ across properties.
    for detail in details:
        detail["paired"] = detail["measurement_id"] not in missing
    summary, paired = [], []
    for (model, key, category), rows in groups.items():
        labels = dict(model_id=model, property=key, category=category)
        summary.append({**labels, **metrics(rows)})
        paired.append({**labels, **metrics(rows, paired=True)})
    return {"summary": summary, "paired_summary": paired, "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV with smiles,property,value,source,category")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report")
    args = parser.parse_args()
    try:
        report = evaluate(read_measurements(args.input))
        data = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(data + "\n")
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
