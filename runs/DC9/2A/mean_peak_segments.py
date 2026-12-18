"""Compare one-second data and five-minute means with the measured peak in 13 periods."""

import argparse
import csv
import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import brentq

DC8 = Path(__file__).resolve().parents[2] / "DC8"
sys.path.insert(0, str(DC8))

from cap_boundaries import CAP_RESOLUTION_W, INFEASIBLE, analyze_boundaries, minimum_cap
from full_cycle import ETA, chosen_config, datetime_s, energy_wh, load_npz, means_for, options, simulate
from select_storage import USABLE_FRACTION

NATIVE = "native"
AVERAGED = "mean300_peak"
FIXED = "1x3000VA/1"
EQUALITY_W = 2 * CAP_RESOLUTION_W
FLOAT_W = 1e-9
ONE_SECOND = np.empty(0, dtype=np.int64)


def methods_for(power, *, eta=ETA):
    means, counts = means_for(power, 300)
    peak = float(power.max())
    return {
        NATIVE: (peak, partial(energy_wh, power, ONE_SECOND, eta=eta)),
        AVERAGED: (peak, partial(energy_wh, means, counts, eta=eta)),
    }


def fixed_limits(methods, device):
    return {
        name: minimum_cap(peak, device["discharge_w"], device["usable_wh"],
                          lambda cap: estimate(cap, device["charge_w"]))
        for name, (peak, estimate) in methods.items()
    }


def reproduce_original(limits, methods, fixed, archived):
    reported_w = {NATIVE: "2270.917", AVERAGED: "2269.716"}
    for name, record in limits.items():
        old = archived["boundaries"]["thresholds"][name][FIXED]
        lower, upper = record["lower_bound_w"], record["minimum_cap_w"]
        if (abs(lower - old["lower_bound_w"]) > FLOAT_W
                or abs(upper - old["minimum_cap_w"]) > FLOAT_W):
            raise ValueError(f"Archived grid bracket not reproduced: {name}")
        estimate = methods[name][1]
        root = brentq(lambda cap: estimate(cap, fixed["charge_w"]) - fixed["usable_wh"],
                      lower, upper, xtol=1e-10)
        if f"{root:.3f}" != reported_w[name]:
            raise ValueError(f"Original reported threshold not reproduced: {name} {root}")
        print(f"Original {name}: root {root:.9f} W, archived grid upper {upper:.6f} W")


def interval_details(time_s, power, methods, catalog, limits, *, eta=ETA):
    low, high = sorted(record["minimum_cap_w"] for record in limits.values())
    if high == low:
        return []
    devices = {item["name"]: item for item in catalog}
    intervals = analyze_boundaries(methods, catalog, [])["catalog_intervals"]
    details = []
    for interval in intervals:
        start = max(low, interval["start_w"])
        end = high if interval["end_w"] is None else min(high, interval["end_w"])
        if end <= start:
            continue
        native = interval["choices"][NATIVE]
        mean = interval["choices"][AVERAGED]
        true_device, mean_device = devices.get(native), devices.get(mean)
        fewer = bool(true_device and mean_device and mean_device["modules"] < true_device["modules"])
        row = {
            "start_w": start, "end_w": end, "width_w": end - start,
            "native_device": native, "mean_peak_device": mean,
            "native_batteries": true_device["modules"] if true_device else None,
            "mean_peak_batteries": mean_device["modules"] if mean_device else None,
            "below_resolution": end - start <= EQUALITY_W + FLOAT_W,
            "underbuy": False,
        }
        if fewer and not row["below_resolution"]:
            midpoint = (start + end) / 2
            for method, expected in ((NATIVE, native), (AVERAGED, mean)):
                choice, _ = chosen_config(midpoint, catalog, *methods[method])
                found = choice["name"] if isinstance(choice, dict) else choice or INFEASIBLE
                if found != expected:
                    raise ArithmeticError(f"Catalogue interval fails midpoint selection: {method} {midpoint}")
            mean_replay = simulate(time_s, power, midpoint, mean_device, eta=eta)
            native_replay = simulate(time_s, power, midpoint, true_device, eta=eta)
            if not mean_replay["exceedance_s"] or native_replay["total_excess_wh"] > 1e-5:
                raise ArithmeticError(f"Underbuy lacks a valid native replay: {midpoint}")
            row.update(underbuy=True, midpoint_w=midpoint, mean_peak_replay=mean_replay,
                       native_excess_wh=native_replay["total_excess_wh"])
        details.append(row)
    if abs(sum(row["width_w"] for row in details) - (high - low)) > FLOAT_W:
        raise ArithmeticError("Catalogue intervals did not cover the fixed-device disagreement band")
    return details


def run(source, *, eta=ETA, usable_fraction=USABLE_FRACTION):
    path = source / "aau_full_power.npz"
    archived = json.loads((source / "result.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != archived["aau_power_sha256"]:
        raise ValueError("Input does not match the archived DC8 source")
    time_s, power, segments, _ = load_npz(path)
    periods = [tuple(period["rows"]) for period in archived["continuous_intervals"]]
    control = tuple(archived["focus_rows"])
    available = {tuple(int(v) for v in segment) for segment in segments}
    if len(periods) != 13 or len(set(periods)) != 13 or control not in periods or not set(periods) <= available:
        raise ValueError("Expected thirteen distinct uninterrupted periods")
    catalog = list(options(1, 0, eta=eta, usable_fraction=usable_fraction))
    fixed = next(item for item in catalog if item["name"] == FIXED)
    records = {}
    # Check the S01 reference case before analyzing the other 12 periods.
    for lo, hi in [control, *(pair for pair in periods if pair != control)]:
        times, wave = time_s[lo:hi], power[lo:hi]
        if np.any(np.diff(times) != 1) or not np.isfinite(wave).all() or np.any(wave < 0):
            raise ValueError(f"Invalid original samples: [{lo}, {hi})")
        methods = methods_for(wave, eta=eta)
        limits = fixed_limits(methods, fixed)
        if (lo, hi) == control and eta == ETA and usable_fraction == USABLE_FRACTION:
            reproduce_original(limits, methods, fixed, archived)
        native, mean = (limits[key]["minimum_cap_w"] for key in (NATIVE, AVERAGED))
        delta = native - mean
        details = interval_details(times, wave, methods, catalog, limits, eta=eta)
        underbuy = [row for row in details if row["underbuy"]]
        records[(lo, hi)] = {
            "role": "original_control" if (lo, hi) == control else "additional_period",
            "start_local": datetime_s(times[0]), "end_local": datetime_s(times[-1]),
            "start_row": lo, "end_row_exclusive": hi, "duration_s": hi - lo,
            "duration_h": f"{(hi - lo) / 3600:.9f}",
            "last_mean_block_s": (hi - lo - 1) % 300 + 1,
            "shared_peak_w": f"{wave.max():.9f}",
            "native_lower_bound_w": f'{limits[NATIVE]["lower_bound_w"]:.9f}',
            "native_min_cap_w": f"{native:.9f}",
            "mean_peak_lower_bound_w": f'{limits[AVERAGED]["lower_bound_w"]:.9f}',
            "mean_peak_min_cap_w": f"{mean:.9f}",
            "signed_difference_w": f"{delta:.9f}",
            "numerically_equal": int(abs(delta) <= EQUALITY_W + FLOAT_W),
            "underbuy_subinterval_count": len(underbuy),
            "underbuy_width_w": f'{sum(row["width_w"] for row in underbuy):.9f}',
            "catalog_subintervals_json": json.dumps(details, allow_nan=False, separators=(",", ":")),
        }
    return [dict(period_id=f"S{i:02}", **records[pair]) for i, pair in enumerate(periods, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DC8)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".csv"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = run(args.source_dir)
    with args.output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    extra = [row for row in rows if row["role"] == "additional_period"]
    equal = sum(row["numerically_equal"] for row in extra)
    widths = [float(row["underbuy_width_w"]) for row in extra]
    print(f"Additional periods: {equal} equal, {len(extra)-equal} different, "
          f"{sum(w > 0 for w in widths)} underbuy. Width median {median(widths):.6f} W, "
          f"maximum {max(widths):.6f} W.")


if __name__ == "__main__":
    main()
