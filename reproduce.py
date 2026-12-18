"""Reproduce the storage sizing experiments offline from the included measurements."""

import csv
import json
from pathlib import Path
from shutil import copyfile, copytree, ignore_patterns
from subprocess import DEVNULL, run
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def experiment(work, *args):
    print('Running', args[0], flush=True)
    run([sys.executable, "-B", *args], cwd=work, check=True, stdout=DEVNULL)


def compare_summaries(records):
    """Reconstruct the decision from the peak and one energy value per eligible charge rate."""
    rows = []
    for source in records["sources"]:
        traces = source["confirmation_runs"] if source["paired_runs"] else source["runs"]
        for trace in traces:
            for case in trace["cases"]:
                if case["state"] != "in_catalog":
                    continue
                selected = case["selected"]
                reference = selected["native"]
                estimates = case["energy_wh_by_charge_w"]
                charge = str(reference["charge_w"])
                required = estimates[charge]["native"]
                margin = reference["usable_wh"] - required
                if selected["known_catalog_fixed"] != reference:
                    raise ArithmeticError("The exact summary changed the selected equipment")
                for method in ("peak_10", "peak_mean_20", "min_peak_mean_30", "hybrid"):
                    extra = estimates[charge][method] - required
                    if (extra <= margin + records["tolerance"]) != (selected[method] == reference):
                        raise ArithmeticError("Capacity margin check failed")
                rows.append(dict(
                    trace=trace["run_id"], readings=trace["samples_used"], cap_w=case["cap_w"],
                    peak_w=trace["peak_w"], retained_values=1+len(estimates),
                    inverter_and_modules=reference["name"], required_wh=required, spare_wh=margin,
                    capacity_wh_by_charge_w={k: v["known_catalog_fixed"] for k,v in estimates.items()},
                ))
    return rows


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    # The original scripts read intermediate results from their own run directories.
    # Isolate each run so that rerunning the same command never reuses old results.
    with TemporaryDirectory() as temp:
        work = Path(temp)
        copytree(ROOT / "runs", work, dirs_exist_ok=True,
                 ignore=ignore_patterns("*.json", "*.csv", "__pycache__"))
        paths = {
            "DC6/result.json": "discharge_65.json",
            "DC6/power_headroom_result.json": "discharge_100.json",
            "DC7/result.json": "storage_sizing.json",
            "DC8/result.json": "full_traces.json",
            "DC9/2A/mean_peak_segments.csv": "periods.csv",
            "DC10/2A/soc_efficiency_periods.csv": "sensitivity.csv",
        }
        for extra, path in [((), "DC6/result.json"),
                            (("--release-power-floor",), "DC6/power_headroom_result.json")]:
            experiment(work, "DC6/replay.py", "DC6/serving_source.zip", "DC6/sweetspot_source.zip",
                       *extra, "--output", path)
        experiment(work, "DC7/select_storage.py", "DC7/mlperf_source.zip", "DC7/aau_source.zip",
                   "--output", "DC7/result.json")
        for extra in [(), ("--boundaries",)]:
            experiment(work, "DC8/full_cycle.py", "DC8/aau_full_power.npz",
                       "--output", "DC8/result.json", *extra)
        experiment(work, "DC9/2A/mean_peak_segments.py")
        experiment(work, "DC10/2A/soc_efficiency.py")
        for path, name in paths.items():
            copyfile(work / path, out / name)

    def read(name):
        return json.loads((out / name).read_text(encoding="utf-8"))

    summaries = compare_summaries(read("storage_sizing.json"))
    if sorted(row["retained_values"] for row in summaries) != [6, 6, 7]:
        raise ArithmeticError("Unexpected number of retained values")
    full = read("full_traces.json")
    cases = [c for period in full["continuous_intervals"] for c in period["cases"]]
    matches = sum(all(m["equipment"] == c["methods"]["native"]["equipment"]
                      for m in c["methods"].values()) for c in cases)
    with (out / "periods.csv").open(encoding="utf-8-sig", newline="") as f:
        widths = [float(row["underbuy_width_w"]) for row in csv.DictReader(f)]
    with (out / "sensitivity.csv").open(encoding="utf-8-sig", newline="") as f:
        grid = list(csv.DictReader(f))
    report = dict(exact_summaries=summaries, preset_agreements=matches, preset_cases=len(cases),
                  periods_with_undersizing=sum(w > 0 for w in widths), max_width_w=max(widths),
                  sensitivity_cases=len(grid),
                  sensitivity_undersizing=sum(float(row["underbuy_width_w"]) > 0 for row in grid))
    for rating in [65, 100]:
        trials = [t for s in read(f"discharge_{rating}.json")["sources"] for t in s["runs"]]
        report[f"discharge_{rating}"] = {
            "mean_shortfalls": sum(c["insufficient"]["mean_10_samples"] for t in trials for c in t["cases"]),
            "loss_shortfalls": sum(c["infeasible_shortcut"] for t in trials for c in t["loss_diagnostic_cases"]),
        }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Results saved in {out}")


if __name__ == "__main__":
    main()
