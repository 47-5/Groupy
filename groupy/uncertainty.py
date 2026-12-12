"""Linearized parameter uncertainty for the MG model (Hukkerikar et al., Eq. 11)."""

from collections.abc import Mapping, Sequence
from math import isfinite, log, sqrt

import numpy as np

from groupy.gc_properties import contribution_sum, missing_coefficients
from groupy.gp_loader import Loader

TB_INTERVAL_COLUMNS = ("Tb_standard_error/K", "Tb_95_low/K", "Tb_95_high/K")
TB_INTERVAL_UNAVAILABLE = "Tb 95% CI unavailable (requires Table 7 coverage and simultaneous Tb)"

# Table 7: only the simultaneous Tb submatrix for the groups in Table 6.
_TB_LABELS = ("Tb0", "f_015", "f_016", "f_020", "t_051", "t_053", "t_062")
_LOWER = np.array([
    [0.0781, 0, 0, 0, 0, 0, 0],
    [-0.00028, 2.9e-5, 0, 0, 0, 0, 0],
    [-0.0017, 7.0e-6, 0.0101, 0, 0, 0, 0],
    [-0.00079, -1.4e-5, -8.1e-5, 0.00021, 0, 0, 0],
    [3.79e-5, -0.0001, -0.0112, 0.00020, 0.01465, 0, 0],
    [0.00017, -5.3e-5, -0.0101, 4.58e-6, 0.011201, 0.01262, 0],
    [-8.84e-5, -7.0e-5, -0.0192, 0.00019, 0.020194, 0.01936, 0.06496],
])
_TB_COV = _LOWER + np.tril(_LOWER, -1).T


def propagated_standard_error(
    sensitivity: Mapping[str, float],
    labels: Sequence[str],
    covariance: Sequence[Sequence[float]] | np.ndarray,
) -> float:
    """Return sqrt(J C J.T) for a scalar property and a named parameter covariance.

    Include all fitted constants in the sensitivity. Extra matrix parameters
    must have zero sensitivity. This is not the residual SD of the fit.
    """
    if len(labels) == 0 or len(set(labels)) != len(labels):
        raise ValueError("Covariance labels must be nonempty and unique.")
    absent = set(sensitivity).difference(labels)
    if absent:
        raise ValueError(f"Missing covariance for {sorted(absent)}")
    matrix = np.asarray(covariance, dtype=float)
    gradient = np.array([sensitivity.get(name, 0.0) for name in labels], dtype=float)
    if matrix.shape != (len(labels), len(labels)) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite square covariance matrix matching labels.")
    if not np.isfinite(gradient).all() or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-14):
        raise ValueError("Expected finite sensitivities and symmetric covariance.")
    if np.linalg.eigvalsh(matrix)[0] < -1e-12 * np.max(np.abs(matrix)):
        raise ValueError("Covariance must be positive semidefinite.")
    variance = float(gradient @ matrix @ gradient)
    if not isfinite(variance) or variance < 0:
        raise ValueError("Invalid propagated variance.")
    return sqrt(variance)


def simultaneous_tb_interval(counts, *, labels=None, covariance=None):
    """Compute a 95% parameter confidence interval in K for the 2012 simultaneous Tb fit.

    Supply the group counts without metadata.
    Optional labels and covariance must refer to this same regression.
    """
    if (labels is None) != (covariance is None):
        raise ValueError("Supply both labels and covariance, or neither.")
    if labels is None:
        labels, covariance = _TB_LABELS, _TB_COV
    parameters = Loader().load_parameters("simultaneous")
    return _tb_interval(counts, parameters, labels, covariance)


def _tb_interval(counts, parameters, labels, covariance):
    active = {k: n for k, n in counts.items() if n}
    if not active or any(k not in parameters or k == 1 or n <= 0 for k, n in active.items()):
        raise ValueError("Expected nonzero MG group counts without metadata.")
    if missing_coefficients(active, parameters, "simultaneous", ("Tb",)):
        raise ValueError("Missing Tb coefficients.")
    total = contribution_sum(active, parameters, "Tb")
    if total <= 1:
        raise ValueError("Tb outside model domain.")
    scale = parameters[1]["Tb0"]
    estimate = scale * log(total)
    sensitivity = {"Tb0": log(total), **{k: scale * n / total for k, n in active.items()}}
    se = propagated_standard_error(sensitivity, labels, covariance)
    half_width = 1.9607 * se  # t value used in Section 3.1.2
    return {
        "Tb_standard_error/K": round(se, 4),
        "Tb_95_low/K": round(estimate - half_width, 4),
        "Tb_95_high/K": round(estimate + half_width, 4),
    }


def available_tb_interval(counts, parameters, parameter_type, tb, warnings):
    """Never substitute zero variance for a missing covariance row."""
    if parameter_type != "simultaneous" or tb is None or not set(counts).issubset(_TB_LABELS):
        warnings.append(TB_INTERVAL_UNAVAILABLE)
        return dict.fromkeys(TB_INTERVAL_COLUMNS)
    return _tb_interval(counts, parameters, _TB_LABELS, _TB_COV)
