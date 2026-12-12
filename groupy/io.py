"""Shared file I/O helpers for Groupy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_smiles_file(path: str | Path, *, preserve_missing: bool = False) -> list[str]:
    """Load SMILES. Keep empty records on request so sample positions do not shift."""
    input_path = Path(path)
    suffix = input_path.suffix.lower()

    if suffix == ".txt":
        with input_path.open(encoding="utf-8") as file:
            smiles = [line.strip() for line in file]
    elif suffix == ".csv":
        smiles = _load_smiles_column(pd.read_csv(
            input_path, skip_blank_lines=not preserve_missing, keep_default_na=not preserve_missing,
        ), input_path)
    elif suffix == ".xlsx":
        smiles = _load_smiles_column(pd.read_excel(input_path, keep_default_na=not preserve_missing), input_path)
    else:
        raise ValueError("Input file must use .txt, .csv, or .xlsx format.")

    return smiles if preserve_missing else [item for item in smiles if item]


def write_records_csv(records: list[dict[str, Any]], path: str | Path) -> None:
    """Write result records to a CSV file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Do not promote integer counts to floats when a rejected row has empty cells.
    frame = pd.DataFrame(records, dtype=object)
    if "property_notes" in frame:
        frame["property_notes"] = frame["property_notes"].map(
            lambda notes: json.dumps(notes, ensure_ascii=False) if isinstance(notes, dict) else notes
        )
    frame.to_csv(output_path, index=False)


def write_text_lines(lines: list[str], path: str | Path) -> None:
    """Write one text item per line."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for line in lines:
            file.write(f"{line}\n")


def _load_smiles_column(dataframe: pd.DataFrame, path: Path) -> list[str]:
    if "smiles" not in dataframe.columns:
        raise ValueError(f"{path} must contain a 'smiles' column.")
    return ["" if pd.isna(value) else str(value).strip() for value in dataframe["smiles"]]
