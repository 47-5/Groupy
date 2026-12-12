"""Explicit MG matching functions, grouped by order."""

from functools import lru_cache

from rdkit import Chem


@lru_cache(maxsize=1024)
def query(smarts):
    """Share read-only RDKit queries, bounding retention of variable-length chains."""
    return Chem.MolFromSmarts(smarts)
