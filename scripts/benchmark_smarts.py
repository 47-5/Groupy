"""Compare cached and uncached current SMARTS on the same archived input batch."""

from statistics import median
from time import perf_counter
from pathlib import Path
from unittest.mock import patch

from groupy import matching
from groupy.gp_counter import Counter
from groupy.io import load_smiles_file

EXAMPLE = Path(__file__).resolve().parents[1] / "manual/example/main_-4/SMILES.txt"


def main():
    inputs = load_smiles_file(EXAMPLE)
    counter = Counter()
    times = {"uncached": [], "cached": []}
    baseline = None
    cached = matching.query
    for order in (tuple(times), tuple(reversed(times)), tuple(times)):
        for mode in order:
            cached.cache_clear()
            with patch.object(matching, "query", cached if mode == "cached" else cached.__wrapped__):
                start = perf_counter()
                rows = [counter.count_a_mol(s, raise_on_error=True) for s in inputs]
                times[mode].append(perf_counter() - start)
            if baseline is None:
                baseline = rows
            elif baseline != rows:
                raise RuntimeError("Group counts changed between benchmark runs.")
    original, optimized = median(times["uncached"]), median(times["cached"])
    print(f"{len(inputs)} rows x {len(counter.init_result)} groups identical; median of 3 runs")
    print(f"Uncached: {original:.3f} s; cached: {optimized:.3f} s; speedup: {original / optimized:.2f}x")
    print(cached.cache_info())


if __name__ == "__main__":
    main()
