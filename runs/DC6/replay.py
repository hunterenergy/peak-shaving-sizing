"""Compare storage estimates on measured server and GPU power traces."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

DC5 = Path(__file__).resolve().parents[1] / "DC5" / "2B"
METHOD_FILES = ("telemetry_bounds.py", "check_losses.py")
sys.path.insert(0, str(DC5))

import check_losses
import telemetry_bounds

METHODS = {
    "actual_100ms": "native_reference",
    "mean_1s": "mean_10_samples",
    "peak_1s_upper": "peak_10_samples",
    "peak_mean_2s_upper": "peak_mean_20_samples",
    "min_peak_mean_3s_upper": "min_peak_mean_30_samples",
    "hybrid_3s_upper": "hybrid_30_samples",
}
FIXED = tuple(METHODS.values())[2:5]
HYBRID = "hybrid_30_samples"
TOLERANCE = 1e-6


def audit_soc(power, cap, charge_w, budget_wh, dt_h):
    """Full initial SOC and maximum admissible charging at every step."""
    eta = check_losses.EFFICIENCY
    soc = budget_wh
    minimum_soc = soc
    for difference in power - cap:
        if difference > 0:
            soc -= difference * dt_h / eta
        else:
            soc = min(budget_wh, soc + min(-difference, charge_w) * dt_h * eta)
        minimum_soc = min(minimum_soc, soc)
    return float(max(0.0, -minimum_soc))


def replay(entry, power):
    timestep = float(entry["dt_s"])
    if (power.ndim != 1 or len(power) < 60 or not np.isfinite(power).all()
            or np.min(power) < 0 or np.ptp(power) <= 0
            or not np.isfinite(timestep) or timestep <= 0):
        raise ValueError(f"Invalid run: {entry['run_id']}")
    used_power = power[:len(power) // 60 * 60]
    span = float(used_power.max() - used_power.mean())
    if span <= 0:
        raise ValueError(f"Constant evaluation prefix: {entry['run_id']}")
    dt_h = timestep / 3600
    check_losses.DT = dt_h
    telemetry_bounds.DT = dt_h
    telemetry = telemetry_bounds.compare(used_power)
    loss_cases = check_losses.cases(used_power)["cases"]
    for case in loss_cases:
        budget = case["storage_budget_wh"]
        shortfall = audit_soc(used_power, case["scaled_lossless_cap_w"], case["charge_w"], budget, dt_h)
        exact_shortfall = audit_soc(used_power, case["exact_cap_w"], case["charge_w"], budget, dt_h)
        if abs(shortfall - case["shortfall_wh"]) > TOLERANCE or exact_shortfall > TOLERANCE:
            raise ArithmeticError(f"Loss diagnostic SOC disagreement: {entry['run_id']}")
    for case in telemetry["cases"]:
        caps = {METHODS[key]: value for key, value in case["caps_w"].items()}
        charge = case["charge_fraction"] * span
        deficits = {name: audit_soc(used_power, cap, charge, case["budget_wh"], dt_h)
                    for name, cap in caps.items()}
        floor = float(used_power.max()) - check_losses.DISCHARGE_FRACTION * span
        if any(cap < floor - TOLERANCE for cap in caps.values()):
            raise ArithmeticError(f"Discharge rating violated: {entry['run_id']}")
        for key, failed in case["insufficient"].items():
            if failed != (deficits[METHODS[key]] > TOLERANCE):
                raise ArithmeticError(f"SOC disagreement: {entry['run_id']}, {key}")
        best = min(caps[name] for name in FIXED)
        case.update(caps_w=caps, insufficient={name: value > TOLERANCE for name, value in deficits.items()},
                    soc_shortfall_wh=deficits, best_static_reserve_w=best - caps["native_reference"],
                    hybrid_saving_w=best - caps[HYBRID])

    savings = [case["hybrid_saving_w"] for case in telemetry["cases"]]
    reserve = float(np.median([case["best_static_reserve_w"] for case in telemetry["cases"]]))
    saving = float(np.median(savings))
    return {"run_id": entry["run_id"], "dt_s": timestep, "samples_received": len(power),
            "samples_used": len(used_power), "duration_used_s": len(used_power) * timestep,
            "mean_w": float(used_power.mean()), "peak_w": float(used_power.max()),
            "median_best_static_reserve_w": reserve, "median_hybrid_saving_w": saving,
            "median_saving_to_reserve": saving / reserve if reserve > TOLERANCE else None,
            "wins": sum(value > TOLERANCE for value in savings),
            "losses": sum(value < -TOLERANCE for value in savings),
            "ties": sum(abs(value) <= TOLERANCE for value in savings),
            "worst_saving_w": min(savings), "loss_diagnostic_cases": loss_cases, **telemetry}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--release-power-floor", action="store_true",
                        help="Set the discharge rating to 100%% of peak minus mean instead of 65%%.")
    args = parser.parse_args()
    method_hashes = {file: hashlib.sha256((DC5 / file).read_bytes()).hexdigest()
                     for file in METHOD_FILES}
    if args.release_power_floor:
        check_losses.DISCHARGE_FRACTION = 1.0
        telemetry_bounds.DISCHARGE_FRACTION = 1.0

    sources = []
    for source in args.sources:
        with ZipFile(source) as archive:
            runs = []
            for entry in json.loads(archive.read("manifest.json"))["runs"]:
                power = np.loadtxt(io.BytesIO(archive.read(entry["path"])), dtype=float)
                runs.append(replay(entry, power))
            if not runs or len({run["run_id"] for run in runs}) != len(runs):
                raise ValueError(f"Missing or repeated run identifiers: {source}")
        sources.append({"name": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                        "runs": runs})
    result = {"sources": sources, "method_sha256": method_hashes}
    if args.release_power_floor:
        result["discharge_fraction"] = check_losses.DISCHARGE_FRACTION
    payload = json.dumps(result, allow_nan=False, separators=(",", ":"))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"{sum(len(source['runs']) for source in sources)} measured runs: {args.output}")


if __name__ == "__main__":
    main()
