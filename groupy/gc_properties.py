"""MG coefficients and property transforms from Hukkerikar et al. (2012)."""

from math import fsum, isfinite, log

from groupy.mg_diagnostics import MGChecks


# Tables S2-S7: the bundled workbook stores both **** and printed 0.0000
# as 0. Keep the smaller list (82 fitted zeros) rather than guessing from
# the numeric value or changing Loader's public numeric dictionaries.
_FITTED_ZEROS = {
    "step_wise": {
        "Pc": {"f_072"},
        "ω": {"f_028"},
        "Vc": {"s_042", "s_065", "s_102"},
        "Gf": {"s_042", "s_065", "s_102", "t_049"},
        "Hf": {"s_042", "s_065", "s_071"},
        "Hfus": {
            "s_042", "t_001", "t_003", "t_004", "t_009", "t_012", "t_014", "t_015", "t_016",
            "t_017", "t_022", "t_024", "t_028", "t_031", "t_035", "t_036", "t_038", "t_041",
            "t_043", "t_045", "t_049", "t_050", "t_051", "t_052", "t_053", "t_066",
        },
        "Fp": {"s_019", "s_052", "s_067", "s_102", "t_048"},
        "Hvb": {"s_068", "s_088"},
        "Svb": {"s_068", "s_088"},
        "Hv": {"s_088", "s_097", "t_016"},
        "Tb": {"t_036"},
        "δD": {"t_029"},
        "δP": {"t_029"},
    },
    "simultaneous": {
        "ω": {"f_176", "s_037", "t_024"},
        "Pc": {"s_009", "s_015", "s_098"},
        "Fp": {"s_019", "s_052", "s_067", "s_102", "t_048"},
        "Vc": {"s_042", "s_065", "s_102"},
        "Gf": {"s_042", "s_065", "s_102"},
        "Hfus": {"s_042", "s_102", "t_035", "t_036"},
        "Hv": {"s_088", "s_097", "t_016"},
        "Vm": {"s_037"},
        "Hvb": {"s_068", "s_088"},
        "Svb": {"s_068", "s_088"},
    },
}

EXTENDED_COLUMNS = {
    "LogKow": "logKow",
    "Hvb": "delta_Hvap_Tb/(kJ/mol)",
    "Svb": "delta_Svap_Tb/(J/mol/K)",
    "δD": "Hansen_D/(MPa^0.5)",
    "δP": "Hansen_P/(MPa^0.5)",
    "δH": "Hansen_H/(MPa^0.5)",
    "δ": "Hildebrand/(MPa^0.5)",
    "ω": "acentric_factor",
    "AiT": "autoignition_temperature/K",
}


def missing_coefficients(counts, parameters, parameter_type, keys):
    """Return missing coefficient names and contributing groups, ignoring zero counts."""
    fitted = _FITTED_ZEROS[parameter_type]
    missing = {}
    for key in keys:
        zeros = fitted.get(key, ())
        groups = [g for g, n in counts.items() if n and parameters[g][key] == 0 and g not in zeros]
        if groups:
            missing[key] = groups
    return missing


def contribution_sum(counts, parameters, key):
    return fsum(n * parameters[g][key] for g, n in counts.items() if n)


def extended_properties(counts, parameters, parameter_type, warnings):
    """Evaluate Table 2 and Table S1, including the separate two-part AiT model."""
    # Direct callers can still provide the original list of note messages.
    checks = warnings if isinstance(warnings, MGChecks) else MGChecks(warnings)
    warn = checks.warn
    constants = parameters[1]
    offsets = {"LogKow": "Kow0", "Hvb": "Hvb0", "Svb": "Svb0", "δ": "δ0"}
    results = dict.fromkeys(EXTENDED_COLUMNS.values())
    for key, column in EXTENDED_COLUMNS.items():
        if key == "AiT" and parameter_type != "simultaneous":
            warn(column, "AiT requires simultaneous parameters")
            continue
        keys = ("AiT1", "AiT2") if key == "AiT" else (key,)
        missing = missing_coefficients(counts, parameters, parameter_type, keys)
        if missing:
            for k, groups in missing.items():
                warn(column, f"Missing {EXTENDED_COLUMNS.get(k, k)}: {','.join(groups)}")
            continue

        total = contribution_sum(counts, parameters, keys[0])
        if key == "AiT":
            try:
                value = (constants["Ait1b"] * 10.0 ** (-total) + constants["Ait2b"]
                         + contribution_sum(counts, parameters, "AiT2"))
            except OverflowError:
                warn(column, "AiT outside model domain")
                continue
        elif key == "ω":
            # [exp(omega / a)] ** b - c = sum (not exp((omega / a) ** b)).
            argument = total + constants["ωc"]
            if argument <= 0:
                warn(column, "Acentric factor outside log domain")
                continue
            value = constants["ωa"] * log(argument) / constants["ωb"]
        elif key in offsets:
            value = total + constants[offsets[key]]
        else:
            value = total  # Hansen components have no universal offset.

        if not isfinite(value) or (key in ("AiT", "Hvb", "Svb") and value <= 0):
            warn(column, f"{column} outside model domain")
            continue
        if key == "AiT" and not 300 <= value <= 1500:
            warn(column, "AiT outside Fig. S7(r) plotted range (300-1500 K)", review=True)
        if key in ("δD", "δP", "δH", "δ") and value < 0:
            warn(column, f"Negative {column} estimate", review=True)
        results[column] = round(value, 6 if key == "ω" else 4)
    return results
