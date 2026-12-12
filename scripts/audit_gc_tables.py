"""Compare 2012 SI Tables S2-S7 with the installed Groupy workbook and zero mask.

Run with an editable Groupy installation and the optional pypdfium2 package.
This checks the specific 76-page SI layout, not arbitrary PDF tables.
"""

import argparse
import re
from pathlib import Path

import pypdfium2 as pdf

from groupy.gc_properties import missing_coefficients
from groupy.gp_loader import Loader


# Pages within each 24-page block: first part, continuation, next table.
_TABLES = (("f", 220, 0, 5, 10), ("s", 130, 10, 14, 18), ("t", 74, 18, 21, 24))
_COMMON = "Tb Tc Pc Vc Tm Gf Hf Hfus LogKow"
_TAIL = "Hvb Svb δD δP δH δ"
_BLOCKS = {
    "step_wise": (18, _COMMON, f"Fp Hv {_TAIL} ω Vm"),
    "simultaneous": (42, f"{_COMMON} Fp Hv", f"{_TAIL} AiT1 AiT2 ω Vm"),
}


def extract_rows(document, first, stop, size, width):
    pages = []
    for index in range(first - 1, stop - 1):
        page = document[index]
        try:
            pages.append(page.get_textpage().get_text_bounded().replace("\r", ""))
        finally:
            page.close()
    text = "\n".join(pages).replace("***\n*", "****").replace("−", "-").replace("-\n", "-")
    for index in range(1, size + 1):
        start = re.search(rf"(?:^|\n){index}(?![\d.])", text)
        if not start:
            raise ValueError(f"SI page block {first}: cannot find row {index}")
        text = text[start.end():]
        end = re.search(rf"(?:^|\n){index + 1}(?![\d.])", text)
        row = (text[:end.start()] if end else text).split("\na The")[0]
        # A few cells wrap their fourth decimal digit into the next line/column.
        row = re.sub(r"(\.\d{3})\s+(\d)(?=\d{2}\.\d{4}|\*\*\*\*|\s)", r"\1\2", row)
        values = re.findall(r"\*{4}|-?\d+\.\d{1,4}", row)
        if len(values) != width:
            raise ValueError(f"SI page block {first}, row {index}: expected {width} values, got {values}")
        yield index, values


def audit(document):
    if len(document) != 76:
        raise ValueError("Expected the 76-page supplementary material, not the 19-page article.")
    checked = absent = zeros = 0
    for method, (base, left, right) in _BLOCKS.items():
        parameters = Loader().load_parameters(method)
        for prefix, size, start, middle, end in _TABLES:
            for low, high, section in ((start, middle, left), (middle, end, right)):
                keys = section.split()
                for index, values in extract_rows(document, base + low, base + high, size, len(keys)):
                    group = f"{prefix}_{index:03d}"
                    missing = missing_coefficients({group: 1}, parameters, method, keys)
                    for key, printed in zip(keys, values):
                        expected = None if printed == "****" else float(printed)
                        actual = parameters[group][key]
                        if actual != (expected or 0) or (key in missing) != (expected is None):
                            raise ValueError(f"{method} {group} {key}: SI={printed}, workbook={actual}, "
                                             f"marked missing={key in missing}")
                        checked += 1
                        absent += expected is None
                        zeros += expected == 0
    print(f"Verified {checked} cells: {absent} missing, {zeros} printed zeros.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supplement", type=Path)
    args = parser.parse_args()
    with pdf.PdfDocument(args.supplement) as supplement:
        audit(supplement)
