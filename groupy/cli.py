"""Command-line interface for Groupy.

The legacy interactive menu is still available, but new subcommands should call
the library API directly so they can also be reused by future GUI code.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from groupy.prediction import ModelRegistry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="Groupy",
        description="Groupy command-line tools for molecular analysis.",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser(
        "interactive",
        help="start the legacy interactive menu",
    )

    count_parser = subparsers.add_parser(
        "count",
        help="count molecular groups",
    )
    count_input = count_parser.add_mutually_exclusive_group(required=True)
    count_input.add_argument(
        "--smiles",
        help="SMILES string to analyze",
    )
    count_input.add_argument(
        "--input",
        type=Path,
        help="txt, csv, or xlsx file containing SMILES values",
    )
    count_parser.add_argument(
        "--fingerprint-version",
        choices=("current", "legacy"),
        default="current",
        help="group rules (default: current; legacy reproduces Groupy 3.0.0 fingerprints)",
    )
    count_parser.add_argument(
        "--strict",
        action="store_true",
        help="require connected, fully assigned molecules and abort before export on any error",
    )
    count_parser.add_argument(
        "--include-zero",
        action="store_true",
        help="include groups with zero counts in the output",
    )
    count_parser.add_argument(
        "--no-smiles",
        action="store_true",
        help="omit the input SMILES from the output",
    )
    count_parser.add_argument(
        "--output",
        type=Path,
        help="optional CSV path for saving the result",
    )

    calculate_parser = subparsers.add_parser(
        "calculate",
        help="calculate molecular properties",
    )
    calculate_input = calculate_parser.add_mutually_exclusive_group(required=True)
    calculate_input.add_argument(
        "--smiles",
        help="SMILES string to analyze",
    )
    calculate_input.add_argument(
        "--input",
        type=Path,
        help="txt, csv, or xlsx file containing SMILES values",
    )
    calculate_parser.add_argument(
        "--parameter-type",
        choices=["step_wise", "simultaneous"],
        default="step_wise",
        help="group contribution parameter type",
    )
    calculate_parser.add_argument(
        "--extended",
        action="store_true",
        help="include extended MG properties and available simultaneous Tb intervals",
    )
    calculate_parser.add_argument(
        "--no-check-hydrocarbon",
        action="store_true",
        help="calculate combustion-related properties without hydrocarbon filtering",
    )
    calculate_parser.add_argument(
        "--output",
        type=Path,
        help="optional CSV path for saving the result",
    )

    subparsers.add_parser("models", help="list available prediction models")
    predict_parser = subparsers.add_parser("predict", help="predict with model metadata")
    predict_input = predict_parser.add_mutually_exclusive_group(required=True)
    predict_input.add_argument("--smiles", help="SMILES string to analyze")
    predict_input.add_argument("--input", type=Path, help="SMILES file (txt, csv, xlsx)")
    predict_parser.add_argument("--model", help="model ID from Groupy models (default: mg-stepwise)")
    predict_parser.add_argument("--extended", action="store_true", help="include extended MG properties")
    predict_parser.add_argument("--no-check-hydrocarbon", action="store_true", help="disable MG hydrocarbon filtering")
    predict_parser.add_argument("--output", type=Path, help="optional CSV path")

    convert_parser = subparsers.add_parser(
        "convert",
        help="convert one molecular file to another format",
    )
    convert_parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="input molecule file",
    )
    convert_parser.add_argument(
        "--from",
        dest="from_format",
        required=True,
        help="input file format, such as xyz or mol",
    )
    convert_parser.add_argument(
        "--to",
        dest="to_format",
        required=True,
        help="output file format, such as mol2 or pdb",
    )
    convert_parser.add_argument(
        "--output",
        type=Path,
        help="optional output file path",
    )

    return parser


def _run_legacy_interactive() -> int:
    from groupy.groupy_main import main as legacy_main

    legacy_main()
    return 0


def _run_count(args: argparse.Namespace) -> int:
    from groupy.api import count_many_smiles, load_smiles_file, write_records_csv

    try:
        records = count_many_smiles(
            [args.smiles] if args.smiles is not None else load_smiles_file(args.input, preserve_missing=True),
            fingerprint_version=args.fingerprint_version,
            include_zero=args.include_zero,
            include_smiles=not args.no_smiles,
            strict=True if args.strict else None,
            continue_on_error=not args.strict,
        )
        if args.output:
            write_records_csv(records, args.output)
        else:
            print(_format_json_output(records, single=args.smiles is not None))
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    return 0


def _run_calculate(args: argparse.Namespace) -> int:
    from groupy.api import calculate_many_smiles, calculate_smiles, load_smiles_file, write_records_csv

    check_hydrocarbon = not args.no_check_hydrocarbon
    if args.smiles is not None:
        records = [
            calculate_smiles(
                args.smiles,
                check_hydrocarbon=check_hydrocarbon,
                parameter_type=args.parameter_type,
                extended=args.extended,
            )
        ]
    else:
        records = calculate_many_smiles(
            load_smiles_file(args.input),
            check_hydrocarbon=check_hydrocarbon,
            parameter_type=args.parameter_type,
            extended=args.extended,
        )

    if args.output:
        write_records_csv(records, args.output)
    else:
        print(_format_json_output(records, single=args.smiles is not None))

    return 0


def _run_predict(args: argparse.Namespace, registry: ModelRegistry | None) -> int:
    from groupy.api import load_smiles_file, predict_many_smiles, write_records_csv
    from groupy.prediction import DEFAULT_MODEL

    single = args.smiles is not None
    try:
        records = predict_many_smiles(
            [args.smiles] if single else load_smiles_file(args.input, preserve_missing=True),
            model=DEFAULT_MODEL if args.model is None else args.model,
            registry=registry,
            extended=args.extended,
            check_hydrocarbon=not args.no_check_hydrocarbon,
        )
        if args.output:
            write_records_csv(records, args.output)
        else:
            print(_format_json_output(records, single=single))
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _run_convert(args: argparse.Namespace) -> int:
    from groupy.api import convert_file
    from groupy.exceptions import ConversionError

    try:
        output_path = convert_file(
            args.input,
            from_format=args.from_format,
            to_format=args.to_format,
            output_path=args.output,
        )
    except (ConversionError, ImportError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(_format_json_output([{"output": str(output_path)}], single=True))
    return 0


def _format_json_output(records: list[dict], *, single: bool) -> str:
    payload = records[0] if single else records
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def main(argv: Sequence[str] | None = None, *, registry: ModelRegistry | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None or args.command == "interactive":
        return _run_legacy_interactive()
    if args.command == "count":
        return _run_count(args)
    if args.command == "calculate":
        return _run_calculate(args)
    if args.command == "models":
        from groupy.api import list_models

        print(_format_json_output(list_models(registry=registry), single=False))
        return 0
    if args.command == "predict":
        return _run_predict(args, registry)
    if args.command == "convert":
        return _run_convert(args)

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
