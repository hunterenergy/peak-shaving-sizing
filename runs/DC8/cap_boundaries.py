"""Invert fixed-device feasibility and locate changes in ordered catalog choices."""

from functools import lru_cache
from math import ceil, inf, isfinite, nextafter


CAP_RESOLUTION_W = 0.00025
FIXED_DEVICES = ("1x3000VA/1", "1x5000VA/1")
NO_STORAGE = "none"
INFEASIBLE = "infeasible"


def minimum_cap(peak_w, discharge_w, usable_wh, energy):
    """Return the feasible side of a monotone energy-feasibility bracket."""
    floor = max(0.0, peak_w - discharge_w)
    if peak_w - floor > discharge_w:
        floor = nextafter(floor, inf)
    floor_energy = energy(floor)
    if floor_energy <= usable_wh:
        return {
            "minimum_cap_w": floor,
            "lower_bound_w": floor,
            "power_floor_w": floor,
            "energy_at_power_floor_wh": floor_energy,
            "energy_at_minimum_cap_wh": floor_energy,
            "active_limit": "discharge_power" if floor > 0.0 else "zero_import",
        }

    lower_index = int(floor / CAP_RESOLUTION_W)
    upper_index = ceil(peak_w / CAP_RESOLUTION_W)
    upper_energy = energy(peak_w)
    if upper_energy > usable_wh:
        raise ArithmeticError("Energy estimator must allow a cap at the reported peak")
    # The common absolute grid prevents distinct bisection roundoff from creating a tier change.
    while upper_index - lower_index > 1:
        middle_index = (lower_index + upper_index) // 2
        middle = middle_index * CAP_RESOLUTION_W
        if middle >= floor and energy(middle) <= usable_wh:
            upper_index = middle_index
        else:
            lower_index = middle_index
    lower = max(floor, lower_index * CAP_RESOLUTION_W)
    upper = min(peak_w, upper_index * CAP_RESOLUTION_W)
    return {
        "minimum_cap_w": upper,
        "lower_bound_w": lower,
        "power_floor_w": floor,
        "energy_at_power_floor_wh": floor_energy,
        "energy_at_minimum_cap_wh": energy(upper),
        "active_limit": "energy",
    }


def catalog_intervals(thresholds, peaks):
    """Partition nonnegative caps into left-closed, right-open decision intervals."""
    edges = {0.0, *peaks.values()}
    for devices in thresholds.values():
        edges.update(record["minimum_cap_w"] for record in devices.values())
    edges = sorted(edges)
    intervals = []
    for start, end in zip(edges, [*edges[1:], None]):
        choices = {}
        for method, devices in thresholds.items():
            if start >= peaks[method]:
                choices[method] = NO_STORAGE
            else:
                choices[method] = next(
                    (name for name, record in devices.items() if start >= record["minimum_cap_w"]),
                    INFEASIBLE,
                )
        if intervals and intervals[-1]["choices"] == choices:
            intervals[-1]["end_w"] = end
        else:
            intervals.append({"start_w": start, "end_w": end, "choices": choices})
    return intervals


def fixed_device_differences(thresholds):
    differences = {name: [] for name in FIXED_DEVICES}
    for name in FIXED_DEVICES:
        reference = thresholds["native"][name]
        for method, devices in thresholds.items():
            candidate = devices[name]
            reference_cap = reference["minimum_cap_w"]
            candidate_cap = candidate["minimum_cap_w"]
            if method == "native" or reference_cap == candidate_cap:
                continue
            if candidate_cap < reference_cap:
                earlier, later = candidate, reference
                classification = "unsafe_acceptance"
            else:
                earlier, later = reference, candidate
                classification = "conservative_exclusion"
            start, end = earlier["minimum_cap_w"], later["minimum_cap_w"]
            guaranteed_end = later["lower_bound_w"]
            differences[name].append({
                "method": method,
                "classification": classification,
                "start_w": start,
                "end_w": end,
                "width_w": end - start,
                "confirmed_end_w": guaranteed_end if guaranteed_end > start else None,
                "confirmed_width_w": max(0.0, guaranteed_end - start),
            })
    return differences


def analyze_boundaries(methods, catalog, planned_caps):
    """Analyze one common trajectory and a fixed power/energy device catalog.

    Each method is (reported peak W, nonincreasing energy(cap W, charge W) in Wh).
    A catalog choice is the first feasible entry unless the cap itself meets the
    reported peak, in which case the import needs no storage under that method.
    Returned interval ends are exclusive, with None for an unbounded final end.
    """
    if "native" not in methods:
        raise ValueError("The method catalog must include a native reference")
    peaks = {name: float(spec[0]) for name, spec in methods.items()}
    if any(not isfinite(peak) or peak < 0.0 for peak in peaks.values()):
        raise ValueError("Reported peaks must be finite and nonnegative")
    devices = {item["name"]: item for item in catalog}
    if len(devices) != len(catalog) or not set(FIXED_DEVICES).issubset(devices):
        raise ValueError("Expected unique catalog names with the two fixed devices")
    if {NO_STORAGE, INFEASIBLE}.intersection(devices):
        raise ValueError("Catalog device names may not use decision-status labels")
    for item in catalog:
        if any(not isfinite(item[key]) or item[key] < 0.0
               for key in ("usable_wh", "discharge_w", "charge_w")):
            raise ValueError(f"Invalid storage parameters for {item['name']}")

    estimators = {id(spec[1]): spec[1] for spec in methods.values()}
    estimator_ids = {name: id(spec[1]) for name, spec in methods.items()}

    @lru_cache(maxsize=16384)
    def estimate(estimator_id, charge_w, cap_w):
        value = float(estimators[estimator_id](cap_w, charge_w))
        if not isfinite(value) or value < 0.0:
            raise ValueError("Energy estimators must return finite nonnegative Wh")
        return value

    thresholds = {}
    for method, peak in peaks.items():
        estimator_id = estimator_ids[method]
        thresholds[method] = {}
        for name, item in devices.items():
            charge_w = float(item["charge_w"])
            thresholds[method][name] = minimum_cap(
                peak, float(item["discharge_w"]), float(item["usable_wh"]),
                lambda cap_w: estimate(estimator_id, charge_w, cap_w),
            )
    intervals = catalog_intervals(thresholds, peaks)
    decisions = {name: [] for name in peaks}
    for previous, current in zip(intervals, intervals[1:]):
        for method in peaks:
            if previous["choices"][method] != current["choices"][method]:
                decisions[method].append(current["start_w"])

    def evaluate_planned_cap(cap_w):
        by_method = {}
        for method, peak in peaks.items():
            estimator_id = estimator_ids[method]
            choice = NO_STORAGE if cap_w >= peak else INFEASIBLE
            if choice == INFEASIBLE:
                for name, item in devices.items():
                    if (cap_w >= thresholds[method][name]["power_floor_w"]
                            and estimate(estimator_id, float(item["charge_w"]), cap_w) <= item["usable_wh"]):
                        choice = name
                        break
            closest = min(decisions[method], key=lambda edge: abs(cap_w - edge), default=None)
            power_excess = energy_shortfall = None
            if choice == NO_STORAGE:
                power_excess = max(0.0, peaks["native"] - cap_w)
            elif choice in devices:
                item = devices[choice]
                power_excess = max(0.0, peaks["native"] - cap_w - float(item["discharge_w"]))
                actual_energy = estimate(estimator_ids["native"], float(item["charge_w"]), cap_w)
                energy_shortfall = max(0.0, actual_energy - float(item["usable_wh"]))
            by_method[method] = {
                "choice": choice,
                "closest_catalog_change_w": closest,
                "offset_from_closest_catalog_change_w": cap_w - closest if closest is not None else None,
                "offset_from_fixed_device_threshold_w": {
                    name: cap_w - thresholds[method][name]["minimum_cap_w"] for name in FIXED_DEVICES
                },
                "native_discharge_excess_w": power_excess,
                "native_energy_shortfall_wh": energy_shortfall,
            }
        return {"cap_w": cap_w, "by_method": by_method}

    anchors = [float(cap) for cap in planned_caps]
    if any(not isfinite(cap) or cap < 0.0 for cap in anchors):
        raise ValueError("Planning caps must be finite nonnegative W")
    disagreements = [row for row in intervals if any(choice != row["choices"]["native"]
                                                       for choice in row["choices"].values())]
    active = [row for row in disagreements if row["end_w"] is None
              or row["end_w"] - row["start_w"] > 2 * CAP_RESOLUTION_W]
    return {
        "cap_resolution_w": CAP_RESOLUTION_W,
        "no_storage_thresholds_w": peaks,
        "thresholds": thresholds,
        "catalog_intervals": intervals,
        "catalog_disagreement_intervals": active,
        "unresolved_small_disagreement_intervals": len(disagreements) - len(active),
        "fixed_device_misclassification": fixed_device_differences(thresholds),
        "planned_caps": [evaluate_planned_cap(cap) for cap in anchors],
    }
