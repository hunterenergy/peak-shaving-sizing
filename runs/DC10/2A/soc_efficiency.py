"""Test all 13 periods at nine combinations of minimum SOC and one-way efficiency."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

DC9 = Path(__file__).resolve().parents[2] / "DC9" / "2A"
sys.path.insert(0, str(DC9))

from mean_peak_segments import DC8, run
from select_storage import MODULE_WH

SOC_FLOORS = (10, 20, 30)
EFFICIENCIES = (0.85, 0.90, 0.95)


def run_grid():
    baseline = run(DC8)
    with (DC9 / "mean_peak_segments.csv").open(encoding="utf-8-sig", newline="") as stream:
        archived = list(csv.DictReader(stream))
    if [{key: str(value) for key, value in row.items()} for row in baseline] != archived:
        raise ValueError("The baseline does not reproduce the full archived DC9 CSV")

    results = []
    for soc_min in SOC_FLOORS:
        usable_fraction = (100 - soc_min) / 100
        for eta in EFFICIENCIES:
            periods = baseline if (soc_min, eta) == (20, 0.90) else run(
                DC8, eta=eta, usable_fraction=usable_fraction)
            results.extend({
                "soc_min_pct": soc_min,
                "eta_each_direction": f"{eta:.2f}",
                "usable_wh_per_module": f"{MODULE_WH * usable_fraction:.0f}",
                **row,
            } for row in periods)
    return results


def width_stats(rows):
    widths = [float(row["underbuy_width_w"]) for row in rows]
    return {
        "periods": len(rows),
        "underbuy_count": sum(width > 0 for width in widths),
        "median_underbuy_width_w": median(widths),
        "max_underbuy_width_w": max(widths),
    }


def summarize(rows):
    summaries = []
    for soc_min in SOC_FLOORS:
        for eta in EFFICIENCIES:
            group = [row for row in rows if row["soc_min_pct"] == soc_min
                     and row["eta_each_direction"] == f"{eta:.2f}"]
            control, = [row for row in group if row["role"] == "original_control"]
            intervals = [item for item in json.loads(control["catalog_subintervals_json"]) if item["underbuy"]]
            summaries.append({
                "soc_min_pct": soc_min,
                "eta_each_direction": f"{eta:.2f}",
                "usable_wh_per_module": int(control["usable_wh_per_module"]),
                "all_periods": width_stats(group),
                "additional_periods": width_stats([row for row in group if row is not control]),
                "S01_underbuy_intervals_w": [[item["start_w"], item["end_w"]] for item in intervals],
                "S01_underbuy_width_w": float(control["underbuy_width_w"]),
            })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("soc_efficiency_periods.csv"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = run_grid()
    with args.output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for summary in summarize(rows):
        print(json.dumps(summary, separators=(",", ":")))


if __name__ == "__main__":
    main()
