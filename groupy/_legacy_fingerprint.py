"""Compatibility matcher for the 3.0.0 fingerprint at 7bd1d68, not a property model."""

from functools import lru_cache

from rdkit import Chem

from groupy._legacy_patterns import CHAINS, PATTERNS, PRIORITIES


@lru_cache(maxsize=1024)
def _query(smarts):
    return Chem.MolFromSmarts(smarts)


def _patterns(key, mol):
    if key in PATTERNS:
        yield from PATTERNS[key]
        return

    template, minimum, unit = CHAINS[key]
    # The old loop went up to all non-ring atoms. Longer chains cannot
    # match: each repeated unit consumes a distinct acyclic carbon.
    limit = sum(a.GetAtomicNum() == 6 and not a.IsInRing() for a in mol.GetAtoms())
    if template.count("{}") == 1:
        for i in range(minimum, limit + 1):
            yield template.format(unit * i)
    else:
        for i in range(minimum, limit):
            for j in range(minimum, limit - i + 1):
                yield template.format(unit * i, unit * j)


class _LegacyRule:
    """Keep the named callable interface of gp_counter, including joblib pickling."""

    def __init__(self, name):
        self.__name__ = name

    def __call__(self, mol):
        key = self.__name__
        matches = []
        for pattern in _patterns(key, mol):
            matches.extend(mol.GetSubstructMatches(_query(pattern)))
        if key in ("f_016", "f_017"):
            matches = [
                match for match in matches
                if any(not atom.GetIsAromatic() for atom in mol.GetAtomWithIdx(match[0]).GetNeighbors())
                == (key == "f_017")
            ]
        return len(matches), tuple(matches)


def legacy_rules():
    """Build instance-local lists in fingerprint order, with frozen workbook priorities."""
    for prefix, priority in zip("fst", PRIORITIES):
        rules = [_LegacyRule(f"{prefix}_{i:03d}") for i in range(1, len(priority) + 1)]
        yield rules, list(priority)
