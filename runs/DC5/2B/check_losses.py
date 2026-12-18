"""Battery energy, charging losses and import limits for the server and GPU tests."""

import math

import numpy as np


# Set DT to the measured sampling interval in hours before each trace.
DT = 0.1 / 3600
EFFICIENCY = math.sqrt(0.90)
BUDGET_FRACTIONS = (0.05, 0.25, 0.50)
CHARGE_FRACTIONS = (0.10, 0.50)
DISCHARGE_FRACTION = 0.65
RATING_STEP_FRACTIONS = (0.01, 0.05)


def maximum_deficit(increments):
    prefix = np.r_[0.0, np.cumsum(increments)]
    end = int(np.argmax(prefix - np.minimum.accumulate(prefix)))
    start = int(np.argmin(prefix[:end + 1]))
    return float(prefix[end] - prefix[start]), start, end


def energy(power, cap, charge_w, eta_charge, eta_discharge):
    delta = power - cap
    charged = np.minimum(np.maximum(-delta, 0.0), charge_w) * DT
    discharged = np.maximum(delta, 0.0) * DT
    total, start, end = maximum_deficit(discharged / eta_discharge - eta_charge * charged)
    return total, float(charged[start:end].sum()), [start, end]


def lowest_cap(values, energy_budget, lower, upper):
    if values(lower) <= energy_budget:
        return lower
    for _ in range(44):
        middle = (lower + upper) / 2
        if values(middle) <= energy_budget:
            upper = middle
        else:
            lower = middle
    return upper


def rating_disagreement(approximate, exact, minimum, peak, span):
    result = {}
    for fraction in RATING_STEP_FRACTIONS:
        step = fraction * span
        nominal = min(peak, minimum + math.ceil((approximate - minimum) / step - 1e-10) * step)
        real = min(peak, minimum + math.ceil((exact - minimum) / step - 1e-10) * step)
        result[str(fraction)] = {"shortcut_cap_w": nominal, "exact_cap_w": real,
                                 "changed": real > nominal + 1e-7}
    return result


def cases(power):
    average = float(power.mean())
    peak = float(power.max())
    span = peak - average
    discharge_w = DISCHARGE_FRACTION * span
    floor = max(average, peak - discharge_w)
    ideal_baseline = energy(power, average, math.inf, 1.0, 1.0)[0]
    result = []
    for charge_fraction in CHARGE_FRACTIONS:
        charge_w = charge_fraction * span

        def exact(cap):
            return energy(power, cap, charge_w, EFFICIENCY, EFFICIENCY)[0]

        def correction(cap):
            return energy(power, cap, charge_w, 1.0, 1.0)[0] / EFFICIENCY

        for fraction in BUDGET_FRACTIONS:
            budget = fraction * ideal_baseline
            approximate_cap = lowest_cap(correction, budget, floor, peak)
            exact_cap = lowest_cap(exact, budget, floor, peak)
            actual, charge_wh, witness = energy(power, approximate_cap, charge_w, EFFICIENCY, EFFICIENCY)
            assert actual + 1e-9 >= correction(approximate_cap)
            assert exact_cap + 1e-8 >= approximate_cap
            result.append({"charge_fraction": charge_fraction, "charge_w": charge_w, "storage_budget_wh": budget,
                           "budget_fraction": fraction, "exact_cap_w": exact_cap, "scaled_lossless_cap_w": approximate_cap,
                           "extra_import_w": exact_cap - approximate_cap,
                           "actual_required_wh_at_shortcut_cap": actual, "shortfall_wh": max(0.0, actual-budget),
                           "infeasible_shortcut": actual > budget + 1e-6, "power_floor_binds_exact": exact_cap <= floor + 1e-7,
                           "illustrative_rating_grids": rating_disagreement(approximate_cap, exact_cap, floor, peak, span),
                           "witness_charge_wh": charge_wh, "witness_at_shortcut": witness})
    return {"mean_w": average, "peak_w": peak, "discharge_w": discharge_w, "cap_floor_w": floor,
            "ideal_reference_budget_wh": ideal_baseline, "cases": result}
