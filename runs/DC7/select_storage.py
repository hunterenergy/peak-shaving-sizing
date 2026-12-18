"""Select commercial storage configurations from measured AC active power."""

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DC6"))
from replay import audit_soc, check_losses, telemetry_bounds

CAPS = ((3680, 1), (7360, 1), (11000, 3), (22000, 3))
CONFIRMATION_CAPS = ((2300, 1),)
INVERTERS = ((3000, 2200, 35), (5000, 3700, 70), (8000, 5500, 110),
             (10000, 7000, 140), (15000, 10000, 200))
MODULE_WH = 5120
USABLE_FRACTION = 0.8
LOW_VOLTAGE = 44.8
MODULE_AMPS = 100
BMS_AMPS = 500
ETA = 0.9
TOLERANCE = 1e-6
STATIC = ("peak_10", "peak_mean_20", "min_peak_mean_30")


def options(phases, required_w, *, usable_fraction=USABLE_FRACTION, eta=ETA):
    """Order by nominal PCS class and then number of battery modules."""
    for inverter_va, output_w, charger_a in INVERTERS:
        for modules in range(1, 6):
            battery_a = min(modules * MODULE_AMPS, BMS_AMPS)
            discharge_w = min(phases * output_w, LOW_VOLTAGE * battery_a * eta)
            if required_w <= discharge_w + TOLERANCE:
                yield {"name": f"{phases}x{inverter_va}VA/{modules}", "modules": modules,
                       "usable_wh": modules * MODULE_WH * usable_fraction,
                       "charge_w": LOW_VOLTAGE * min(phases * charger_a, battery_a) / eta,
                       "discharge_w": discharge_w}


def summarize(power):
    ten = power.reshape(-1, 10)
    peaks = ten.max(axis=1).repeat(10)
    means = ten.mean(axis=1).repeat(10)
    moments20 = telemetry_bounds.block_summary(power, 20, False)
    moments30 = telemetry_bounds.block_summary(power, 30, True)
    peak = float(power.max())
    span = peak - float(power.mean())
    origin = peak - check_losses.DISCHARGE_FRACTION * span
    hybrid, range_blocks = telemetry_bounds.hybrid_estimator(
        telemetry_bounds.pack_hybrid(power, origin, peak, span))

    def exact(values, cap, charge):
        return check_losses.energy(values, cap, charge, ETA, ETA)[0]

    return {"native": lambda cap, charge: exact(power, cap, charge),
            "known_catalog_fixed": lambda cap, charge: fixed_query_summary(power, cap, charge, check_losses.DT),
            "mean_10": lambda cap, charge: exact(means, cap, charge),
            "peak_10": lambda cap, charge: exact(peaks, cap, charge),
            "peak_mean_20": lambda cap, charge: telemetry_bounds.combine_statistics(
                telemetry_bounds.moment_statistics(moments20, cap, charge)),
            "min_peak_mean_30": lambda cap, charge: telemetry_bounds.combine_statistics(
                telemetry_bounds.moment_statistics(moments30, cap, charge)),
            "hybrid": hybrid}, range_blocks


def fixed_query_summary(power, cap, charge, dt_h):
    """At the sender, retain only running suffix and max deficit for this query."""
    suffix = maximum = 0.0
    for reading in power:
        difference = float(reading) - cap
        drain = difference / ETA if difference > 0 else -ETA * min(-difference, charge)
        suffix = max(0.0, suffix + drain * dt_h)
        maximum = max(maximum, suffix)
    return maximum


def assess_cap(power, cap, phases, estimates, dt_h):
    required_w = max(0.0, float(power.max()) - cap)
    names = tuple(estimates)
    row = {"cap_w": cap, "equivalent_phases": phases, "minimum_discharge_w": required_w,
           "energy_wh_by_charge_w": {}, "candidate_count": 0}
    if required_w <= TOLERANCE:
        row.update(state="no_storage", selected={name: "none" for name in names},
                   selected_shortfalls_wh={name: 0.0 for name in names})
        return row

    catalog = list(options(phases, required_w))
    values = {}
    for charge in sorted({item["charge_w"] for item in catalog}):
        energy = {name: method(cap, charge) for name, method in estimates.items()}
        if abs(energy["known_catalog_fixed"] - energy["native"]) > TOLERANCE:
            raise ArithmeticError("Fixed query summary did not reproduce native energy")
        if any(energy[name] < energy["native"] - TOLERANCE for name in (*STATIC, "hybrid")):
            raise ArithmeticError("Coarse upper bound below native energy")
        values[charge] = energy

    selected, shortfalls = {}, {}
    for name in names:
        choice = next((item for item in catalog
                       if values[item["charge_w"]][name] <= item["usable_wh"] + TOLERANCE), None)
        selected[name] = choice
        shortfall = None if choice is None else audit_soc(
            power, cap, choice["charge_w"], choice["usable_wh"], dt_h)
        if name != "mean_10" and shortfall is not None and shortfall > TOLERANCE:
            raise ArithmeticError(f"Unsafe sizing by {name}")
        shortfalls[name] = shortfall

    order = {item["name"]: index for index, item in enumerate(catalog)}
    best = min((selected[name] for name in STATIC if selected[name] is not None),
               key=lambda item: order[item["name"]], default=None)
    hybrid = selected["hybrid"]
    rank = lambda item: len(catalog) if item is None else order[item["name"]]
    improvement = rank(best) - rank(hybrid)
    row.update(state="in_catalog" if selected["native"] else "catalog_infeasible",
               energy_wh_by_charge_w=values, candidate_count=len(catalog), selected=selected,
               selected_shortfalls_wh=shortfalls, best_generic_fixed=best,
               hybrid_smaller_than_generic=improvement > 0, hybrid_larger_than_generic=improvement < 0)
    return row


def replay(entry, raw, caps=CAPS):
    timestep = float(entry["dt_s"])
    if (raw.ndim != 1 or len(raw) < 600 or not np.isfinite(raw).all()
            or raw.min() < 0 or not np.isfinite(timestep) or not 0 < timestep <= 1.01):
        raise ValueError(f"Ineligible short-interval AC input: {entry['run_id']}")
    power = raw[:len(raw) // 60 * 60]
    dt_h = timestep / 3600
    check_losses.DT = telemetry_bounds.DT = dt_h
    check_losses.EFFICIENCY = telemetry_bounds.EFFICIENCY = ETA
    estimates, range_blocks = summarize(power)
    rows = [assess_cap(power, cap, phases, estimates, dt_h) for cap, phases in caps]
    sent = sum(len(row["energy_wh_by_charge_w"]) for row in rows)
    budget = len(power) // 10
    fixed_fits = sent <= budget
    for row in rows:
        if row["selected"]["known_catalog_fixed"] != row["selected"]["native"]:
            raise ArithmeticError("Fixed query summary did not reproduce the native choice")
        row["best_fixed"] = row["selected"]["known_catalog_fixed"] if fixed_fits else row.get("best_generic_fixed", "none")
        row["hybrid_changes_best_fixed"] = row["selected"]["hybrid"] != row["best_fixed"]
    return {"run_id": entry["run_id"], "dt_s": timestep, "samples_available": len(raw),
            "samples_used": len(power), "mean_w": float(power.mean()), "peak_w": float(power.max()),
            "range_blocks": range_blocks, "summary_budget_values": budget,
            "known_catalog_exact_values": sent, "known_catalog_exact_fits": fixed_fits, "cases": rows}


def aau_rack_total(archive, manifest, entry, single_branch, caps):
    ports = manifest["layout"]["racks_by_measurement_port"]
    racks = [rack for group in ports.values() for rack in group]
    if set(ports) != {"1", "2", "3"} or sorted(racks) != list(range(1, 7)):
        raise ValueError("AAU ports do not represent six disjoint racks")
    columns = [f"Power Ch {port} (W)" for port in (1, 2, 3)]
    reader = csv.DictReader(io.StringIO(archive.read(entry["raw_member"]).decode("utf-8-sig")))
    measurements = np.array([[float(row[column]) for column in columns] for row in reader])
    if not np.array_equal(measurements[:, 0], single_branch) or (measurements < 0).any():
        raise ValueError("AAU primary branch and synchronized raw channels disagree")
    total_entry = dict(entry, run_id=entry["run_id"].removesuffix("-Ch1") + "-IT-total")
    return replay(total_entry, measurements.sum(axis=1), caps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sources = []
    for path in args.sources:
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            runs, paired, confirmation = [], [], []
            for entry in manifest["runs"]:
                power = np.loadtxt(io.BytesIO(archive.read(entry["path"])))
                has_rack_total = "racks_by_measurement_port" in manifest.get("layout", {})
                if has_rack_total and entry.get("load_percent") == 100:
                    confirmation.append(aau_rack_total(archive, manifest, entry, power, CONFIRMATION_CAPS))
                    continue
                runs.append(replay(entry, power))
                if has_rack_total:
                    paired.append(aau_rack_total(archive, manifest, entry, power, CAPS))
        sources.append({"archive": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "runs": runs, "paired_runs": paired, "confirmation_runs": confirmation})
    payload = json.dumps({"caps_and_phases": CAPS, "inverters_va_w_dc_a": INVERTERS,
                          "confirmation_cap_and_phases": CONFIRMATION_CAPS,
                          "battery_module_wh": MODULE_WH, "usable_fraction": USABLE_FRACTION,
                          "tolerance": TOLERANCE, "efficiency_per_direction": ETA,
                          "sources": sources}, separators=(",", ":"), allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(Counter(row["state"] for source in sources for run in source["runs"] for row in run["cases"]))


if __name__ == "__main__":
    main()
