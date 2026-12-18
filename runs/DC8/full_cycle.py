"""Apply the equipment catalog to uninterrupted Aalborg and server records."""

import argparse
import csv
import hashlib
import io
import json
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DC7"))
from select_storage import CAPS, CONFIRMATION_CAPS, ETA, TOLERANCE, check_losses, options, telemetry_bounds

DT_H = 1 / 3600
AAU_CAPS = CONFIRMATION_CAPS + CAPS
MIN_SAMPLES = 1800
MIN_DWELL = 60
SAFE = ("native", "range30", "hybrid30")


@njit
def depletion_rate(load, cap, charge, eta=ETA):
    gap = load - cap
    return gap / eta if gap > 0 else -eta * min(-gap, charge)


@njit
def energy_wh(power, durations, cap, charge, eta=ETA):
    suffix = need = 0.0
    for i in range(len(power)):
        seconds = durations[i] if len(durations) else 1
        suffix = max(0.0, suffix + DT_H * seconds * depletion_rate(power[i], cap, charge, eta))
        need = max(need, suffix)
    return need


@njit
def block_bound_energy(moment_values, ten_peaks, size, use_range, cap, charge):
    suffix = need = 0.0
    for b in range(len(size)):
        if use_range[b]:
            lo, hi, partial, n_top = moment_values[b]
            low = depletion_rate(lo, cap, charge)
            high = depletion_rate(hi, cap, charge)
            extra = depletion_rate(partial, cap, charge) if n_top < size[b] else 0.0
            left = max(0, size[b] - n_top - 1)
            # Descending endpoint allocation maximizes each prefix over admissible blocks.
            total = n_top * high + extra + left * low
            edge = n_top * max(high, 0.0) + max(extra, 0.0) + left * max(low, 0.0)
            prefix = tail = internal = edge
        else:
            total = prefix = internal = floor = 0.0
            for p in ten_peaks[b]:
                total += 10 * depletion_rate(p, cap, charge)
                prefix = max(prefix, total)
                floor = min(floor, total)
                internal = max(internal, total - floor)
            tail = total - floor
        need = max(need, internal, suffix + prefix)
        suffix = max(tail, suffix + total)
    return need * DT_H


def means_for(power, block):
    start = np.arange(0, len(power), block)
    counts = np.minimum(block, len(power) - start)
    return np.add.reduceat(power, start) / counts, counts


def build_methods(power):
    peak = float(power.max())
    methods = {"native": (peak, lru_cache(maxsize=None)(
        lambda cap, charge: float(energy_wh(power, np.empty(0, dtype=np.int64), cap, charge))))}
    for n in (10, 60, 300):
        mu, counts = means_for(power, n)
        estimate = lru_cache(maxsize=None)(lambda cap, charge, mu=mu, counts=counts:
                                           float(energy_wh(mu, counts, cap, charge)))
        methods[f"mean{n}"] = (float(mu.max()), estimate)
        methods[f"mean{n}_peak"] = (peak, estimate)

    start = np.arange(0, len(power), 30)
    sizes = np.minimum(30, len(power) - start)
    low = np.minimum.reduceat(power, start)
    high = np.maximum.reduceat(power, start)
    surplus = np.add.reduceat(power, start) - sizes * low
    span = high - low
    fill = np.clip(np.divide(surplus, span, out=np.zeros_like(low), where=span > 0), 0, sizes)
    top = np.floor(fill)
    moment_values = np.column_stack((low, high, low + (fill - top) * span, top))

    full = len(power) // 30 * 30
    groups = np.ones(len(start), dtype=np.bool_)
    peaks = np.zeros((len(start), 3))
    peaks[:full // 30] = power[:full].reshape(-1, 3, 10).max(axis=2)
    estimate_span = peak - float(power.mean())
    origin = peak - check_losses.DISCHARGE_FRACTION * estimate_span
    telemetry_bounds.DT = DT_H
    telemetry_bounds.EFFICIENCY = ETA
    for i in range(0, full, 18000):
        stop = min(i + 18000, full)
        packed = telemetry_bounds.pack_hybrid(power[i:stop], origin, peak, estimate_span)
        groups[i // 30:stop // 30] = np.signbit(packed[:, 0])
    for name, mask in (("range30", np.ones_like(groups)), ("hybrid30", groups)):
        methods[name] = (peak, lru_cache(maxsize=None)(lambda cap, charge, mask=mask:
                                                       float(block_bound_energy(
                                                           moment_values, peaks, sizes, mask, cap, charge))))
    return methods, int(groups.sum()), 3 * len(sizes)


@njit
def physical_replay(power, cap, discharge_w, charge_w, available_wh, eta=ETA):
    soc = min_soc = available_wh
    largest = total = power_wh = soc_wh = 0.0
    charge_recovered = 0.0
    has_discharged = False
    peak_at = first = -1
    violations = power_seconds = soc_seconds = simultaneous = 0
    for i, load in enumerate(power):
        if load > cap:
            request = load - cap
            rated = min(request, discharge_w)
            delivered = min(rated, soc * eta / DT_H)
            soc = max(0.0, soc - delivered * DT_H / eta)
            has_discharged = has_discharged or delivered > 0
            power_residue = request - rated
            soc_residue = rated - delivered
            exceeded = power_residue + soc_residue
            if exceeded > TOLERANCE:
                first = i if first < 0 else first
                violations += 1
                power_seconds += power_residue > TOLERANCE
                soc_seconds += soc_residue > TOLERANCE
                simultaneous += (power_residue > TOLERANCE and soc_residue > TOLERANCE)
                if exceeded > largest:
                    peak_at = i
                    largest = exceeded
                total += exceeded * DT_H
                power_wh += power_residue * DT_H
                soc_wh += soc_residue * DT_H
        else:
            gained = min(available_wh - soc, eta * min(cap - load, charge_w) * DT_H)
            soc += gained
            if has_discharged:
                charge_recovered += gained
        min_soc = min(min_soc, soc)
    return (largest, total, power_wh, soc_wh, violations, power_seconds, soc_seconds, simultaneous,
            first, peak_at, min_soc, soc, charge_recovered)


def datetime_s(seconds):
    return str(np.datetime64(int(seconds), "s"))


def simulate(time_s, power, cap, config, *, eta=ETA):
    if config is None:
        return None
    discharge, charge, capacity = ((0.0, 0.0, 0.0) if config == "none" else
                                   (config["discharge_w"], config["charge_w"], config["usable_wh"]))
    fields = ("max_excess_w", "total_excess_wh", "power_excess_wh", "soc_excess_wh",
              "exceedance_s", "power_limited_s", "soc_limited_s", "both_limited_s",
              "first_at", "max_at", "minimum_available_wh", "final_available_wh", "post_discharge_charge_wh")
    metrics = dict(zip(fields, physical_replay(power, cap, discharge, charge, capacity, eta)))
    for name in ("first_at", "max_at"):
        index = metrics[name]
        metrics[name] = datetime_s(time_s[index]) if index >= 0 else None
    return metrics


def chosen_config(cap, catalog, peak, estimate):
    if peak <= cap + TOLERANCE:
        return "none", 0.0
    chosen = None
    for item in catalog:
        if peak - cap <= item["discharge_w"] + TOLERANCE:
            need = estimate(cap, item["charge_w"])
            if need <= item["usable_wh"] + TOLERANCE:
                return item, need
            if chosen is None or need - item["usable_wh"] < chosen:
                chosen = need - item["usable_wh"]
    return None, chosen


def sustained_cycle(time_s, power):
    state = np.sign(power - 2300)
    edges = np.r_[0, np.flatnonzero(state[:-1] != state[1:]) + 1, len(state)]
    target = (-1, 1, -1)
    hits = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi - lo >= MIN_DWELL and state[lo] == target[len(hits)]:
            hits.append([datetime_s(time_s[lo]), int(hi - lo)])
            if len(hits) == len(target):
                return hits
    return None


def compare_segment(time_s, power, caps):
    methods, range_blocks, telemetry_values = build_methods(power)
    cases = []
    for cap, phases in caps:
        catalog = list(options(phases, 0))
        audits = {}
        row = {"cap_w": cap, "phases": phases, "methods": {}}
        for name, (peak, estimate) in methods.items():
            config, estimate_wh = chosen_config(cap, catalog, peak, estimate)
            key = config["name"] if isinstance(config, dict) else config
            if key not in audits:
                audits[key] = simulate(time_s, power, cap, config)
            audit = audits[key]
            if name in SAFE and audit and audit["total_excess_wh"] > 1e-5:
                raise ArithmeticError(f"Unsafe conservative choice: {name} {cap}")
            if isinstance(config, dict):
                exact = methods["native"][1](cap, config["charge_w"])
                sum_tolerance = 1e-6 + 1e-10 * abs(exact)
                if name in SAFE and estimate_wh < exact - sum_tolerance:
                    raise ArithmeticError(f"Underestimated exact need: {name} {cap}")
                if name.startswith("mean") and estimate_wh > exact + sum_tolerance:
                    raise ArithmeticError(f"Mean block Jensen bound failed: {name} {cap}")
            row["methods"][name] = {"equipment": config, "estimated_wh_or_min_shortfall_wh": estimate_wh,
                                    "seen_peak_w": peak, "audit": audit}
        cases.append(row)
    return {"start": datetime_s(time_s[0]), "end": datetime_s(time_s[-1]), "samples": len(power),
            "min_w": float(power.min()), "mean_w": float(power.mean()), "max_w": float(power.max()),
            "seconds_below_2300": int((power < 2300).sum()), "seconds_above_2300": int((power > 2300).sum()),
            "sustained_cycle_2300": sustained_cycle(time_s, power), "range_blocks": range_blocks,
            "each_30s_scheme_values": telemetry_values, "cases": cases}


def old_holdout():
    source = Path(__file__).resolve().parents[1] / "DC7" / "aau_source.zip"
    with ZipFile(source) as z:
        manifest = json.loads(z.read("manifest.json"))
        entry, = [line for line in manifest["runs"] if line.get("load_percent") == 100]
        rows = list(csv.DictReader(io.StringIO(z.read(entry["raw_member"]).decode("utf-8-sig"))))
    times = np.array([np.datetime64(row["Time [Date/Time]"].replace(" ", "T"), "s") for row in rows]).astype("int64")
    power = np.array([sum(float(row[f"Power Ch {i} (W)"]) for i in (1, 2, 3)) for row in rows])
    return times, power


def external_ac_replays():
    """Use complete nominal one-second instrument logs, including pre/post-test readings."""
    results = []
    root = Path(__file__).resolve().parents[1]
    for filename, count in (("DC7/mlperf_source.zip", 2), ("DC6/serving_source.zip", 1)):
        source = root / filename
        with ZipFile(source) as archive:
            entries = json.loads(archive.read("manifest.json"))["runs"][:count]
            for entry in entries:
                reader = csv.reader(io.StringIO(archive.read(entry["raw_spl_member"]).decode("utf-8-sig")))
                measured = [(datetime.strptime(row[1], "%m-%d-%Y %H:%M:%S.%f"), float(row[3]))
                            for row in reader if row and row[0] == "Time" and row[2] == "Watts"]
                wall = np.array([t for t, _ in measured], dtype="datetime64[ms]").astype(np.int64)
                gaps = np.diff(wall)
                if gaps.min() < 980 or gaps.max() > 1020:
                    raise ValueError(f"Gap in complete AC meter log: {entry['run_id']}")
                times = wall[0] // 1000 + np.arange(len(wall))
                power = np.array([p for _, p in measured])
                result = compare_segment(times, power, CAPS)
                result.update(run_id=entry["run_id"], archive=filename, source=entry["source"],
                              actual_delta_ms=[int(gaps.min()), int(gaps.max())],
                              meter_clock_start=str(measured[0][0]), meter_clock_end=str(measured[-1][0]),
                              sustained_2300_cycle_is_context_only=True)
                results.append(result)
    return results


def load_npz(path):
    with np.load(path, allow_pickle=False) as bundle:
        return (bundle["time_s"], bundle["power_w"], bundle["segments"],
                json.loads(str(bundle["metadata"].item())))


def audit_boundaries(time_s, power, boundaries, catalog):
    configurations = {item["name"]: item for item in catalog}
    configurations.update(none="none", infeasible=None)
    for interval in boundaries["catalog_disagreement_intervals"]:
        if interval["end_w"] is None:
            continue
        witness = (interval["start_w"] + interval["end_w"]) / 2
        choices = set(interval["choices"].values())
        interval["witness_cap_w"] = witness
        interval["witness_native_replays"] = {
            name: simulate(time_s, power, witness, configurations[name]) for name in sorted(choices)
        }
    for name, rows in boundaries["fixed_device_misclassification"].items():
        for row in rows:
            if row["confirmed_width_w"] <= 0.001:
                continue
            witness = (row["start_w"] + row["confirmed_end_w"]) / 2
            row["witness_cap_w"] = witness
            row["witness_native_replay"] = simulate(time_s, power, witness, configurations[name])
    for planned in boundaries["planned_caps"]:
        cap = planned["cap_w"]
        for method, values in planned["by_method"].items():
            differences = [(interval["start_w"], interval["end_w"])
                           for interval in boundaries["catalog_disagreement_intervals"]
                           if interval["choices"][method] != interval["choices"]["native"]]
            values["distance_to_selection_difference_w"] = min(
                (max(start - cap, cap - end if end is not None else 0, 0)
                 for start, end in differences), default=None)


def run_stage_one(data, checksum):
    time_s, power, segments, metadata = data
    old_time, old_power = old_holdout()
    old = compare_segment(old_time, old_power, CONFIRMATION_CAPS)
    oracle = old["cases"][0]["methods"]["native"]["equipment"]
    if not isinstance(oracle, dict) or oracle["name"] != "1x3000VA/1":
        raise ArithmeticError("Failed to reproduce prior DC7 holdout equipment")
    evaluated = []
    for lo, hi in segments:
        if hi - lo < MIN_SAMPLES:
            continue
        t, p = time_s[lo:hi], power[lo:hi]
        if not (np.diff(t) == 1).all() or not (np.isfinite(p).all() and (p >= 0).all()):
            raise ValueError("Source interval is not a continuous valid AC power series")
        row = compare_segment(t, p, AAU_CAPS)
        offset = int(np.searchsorted(t, old_time[0]))
        overlap = offset + len(old_time) <= len(t) and np.array_equal(t[offset:offset+len(old_time)], old_time)
        row.update(rows=[int(lo), int(hi)], contains_dc7_window=bool(overlap),
                   dc7_matches_w=bool(overlap and np.allclose(p[offset:offset+len(old_time)], old_power,
                                                            rtol=0, atol=1e-9)))
        if overlap:
            row["prior_half_hour_equipment_on_entire_interval"] = simulate(t, p, 2300, oracle)
        evaluated.append(row)

    focus = min(evaluated, key=lambda row: (not bool(row["sustained_cycle_2300"]),
                                           not row["contains_dc7_window"], -row["samples"], row["start"]),
                default=None)
    return {"source_metadata": metadata, "aau_power_sha256": checksum, "total_source_samples": len(time_s),
            "excluded_short_intervals": int(sum(hi - lo < MIN_SAMPLES for lo, hi in segments)),
            "excluded_short_seconds": int(sum(hi - lo for lo, hi in segments if hi - lo < MIN_SAMPLES)),
            "dc7_half_hour": old, "focus_rows": None if focus is None else focus["rows"],
            "continuous_intervals": evaluated, "external_complete_ac_logs": external_ac_replays()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--boundaries", action="store_true")
    args = parser.parse_args()
    checksum = hashlib.sha256(args.source.read_bytes()).hexdigest()
    data = load_npz(args.source)
    if args.boundaries:
        from cap_boundaries import analyze_boundaries

        result = json.loads(args.output.read_text(encoding="utf-8"))
        if checksum != result["aau_power_sha256"] or result["focus_rows"] is None:
            raise ValueError("Stage one did not evaluate this source or any eligible segment")
        lo, hi = result["focus_rows"]
        methods, _, _ = build_methods(data[1][lo:hi])
        catalog = list(options(1, 0))
        result["boundaries"] = analyze_boundaries(methods, catalog, [cap for cap, phases in AAU_CAPS if phases == 1])
        audit_boundaries(data[0][lo:hi], data[1][lo:hi], result["boundaries"], catalog)
        intermediate = args.output.with_suffix(".pending")
        mode = "x"
    else:
        result = run_stage_one(data, checksum)
        intermediate = args.output
        mode = "x"
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with intermediate.open(mode, encoding="utf-8") as stream:
        stream.write(payload + "\n")
    if args.boundaries:
        intermediate.replace(args.output)
    print(f'{len(result["continuous_intervals"])} AAU intervals; focus rows {result["focus_rows"]}')


if __name__ == "__main__":
    main()
