"""Reproduce Figures 2–4 from the peak-shaving experiment outputs."""

import argparse
import csv
import json
import warnings
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


BLUE = "#225F85"
VERMILION = "#AC4A32"
INK = "#212A33"
MUTED = "#56636E"
RULE = "#A6B1B9"
GRID = "#DFE5E9"
FIGSIZE = (6.45, 2.95)
FONT_SIZE = 8

ROOT = Path(__file__).resolve().parent
IMPORT_CAP_KW = 2.30
DISCHARGE_EFFICIENCY = 0.90
MODULE_KWH = 4.096


def read_widths(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = {r["period_id"]: float(r["underbuy_width_w"]) for r in rows}
    ids = [f"S{i:02d}" for i in range(1, 14)]
    if len(rows) != len(ids) or set(values) != set(ids):
        raise ValueError(f"Expected one observation per period S01–S13 in {path}")
    return np.array([values[key] for key in ids])


def read_discharge(path):
    periods = json.loads(path.read_text(encoding="utf-8"))["continuous_intervals"]
    # Original sample indices, with the upper endpoint excluded.
    period, = (row for row in periods if row["rows"] == [321563, 439815])
    minimum_kw = period["min_w"] / 1000
    if minimum_kw <= IMPORT_CAP_KW:
        raise ValueError("Figure 3 requires continuous discharge above the cap")
    return period["samples"] / 3600, minimum_kw, period["mean_w"] / 1000


def read_counts(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    trials = [run for source in data["sources"] for run in source["runs"]]

    def index(field):
        cases = [(run["run_id"], case) for run in trials for case in run[field]]
        keyed = {(name, c["charge_fraction"], c["budget_fraction"]): c
                 for name, c in cases}
        if len(cases) != 36 or len(keyed) != 36:
            raise ValueError(f"Expected 36 distinct {field} in {path}")
        return keyed

    cases = index("cases")
    diagnostic = index("loss_diagnostic_cases")
    if cases.keys() != diagnostic.keys():
        raise ValueError(f"Unpaired loss diagnostics in {path}")

    def shortfalls(method):
        return sum(c["insufficient"][method] for c in cases.values())

    # The last row represents four methods only when their counts agree.
    methods = ("peak_10_samples", "peak_mean_20_samples",
               "min_peak_mean_30_samples", "hybrid_30_samples")
    totals = {shortfalls(method) for method in methods}
    if len(totals) != 1:
        raise ValueError("Summary methods no longer share a common count")
    counts = (sum(c["power_floor_binds_exact"] for c in diagnostic.values()),
              shortfalls("mean_10_samples"),
              sum(c["infeasible_shortcut"] for c in diagnostic.values()),
              totals.pop())
    return cases.keys(), counts


def configure_style():
    family = "Times New Roman"
    try:
        font_manager.findfont(family, fallback_to_default=False)
    except ValueError:
        family = "STIXGeneral"
        warnings.warn("Times New Roman unavailable. Using Matplotlib's STIXGeneral.")
    mpl.rcParams.update({
        "font.family": family,
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    })


def underbuy_sensitivity(period_widths):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.135, right=0.953, bottom=0.207, top=0.913)
    widths = np.sort(period_widths[1:])
    left, right = 0.001, 3.0
    stops = widths[(widths > left) & (widths < right)]
    edges = np.r_[left, np.unique(stops), right]
    midpoints = np.sqrt(edges[:-1] * edges[1:])
    counts = np.count_nonzero(widths[:, None] >= midpoints, axis=0)

    ax.set_xscale("log")
    ax.stairs(counts, edges, baseline=None, color=BLUE, linewidth=1.55, zorder=3)
    ax.annotate("S02–S13", (left, counts[0]), xytext=(5, 5),
                textcoords="offset points", ha="left", va="bottom", color=BLUE)
    s01 = period_widths[0]
    ax.axvline(s01, color=VERMILION, linewidth=0.95, linestyle=(0, (4, 3)), zorder=2)
    ax.annotate(
        f"S01 interval width: {s01:.3f} W", (s01, 11.0), xytext=(-6, 0),
        textcoords="offset points", ha="right", va="center", color=VERMILION,
    )
    marked_reductions = (0.01, 0.1, 1.0)
    for reduction, (dx, dy) in zip(marked_reductions, [(5, 5), (5, 5), (-5, 5)]):
        count = np.count_nonzero(widths >= reduction)
        ax.plot(reduction, count, "o", color=BLUE, markeredgecolor="white",
                markeredgewidth=0.7, markersize=4.5, zorder=4)
        ax.annotate(str(count), (reduction, count), xytext=(dx, dy),
                    textcoords="offset points", color=BLUE,
                    ha="left" if dx > 0 else "right", va="bottom")

    ax.set(xlim=(left, right), ylim=(-0.25, 12.35),
           xlabel="Import cap reduction from each 1 s threshold (W)",
           ylabel="Periods undersized\nby one battery module")
    ax.set_xticks([0.001, 0.01, 0.1, 1, 3], ["0.001", "0.01", "0.1", "1", "3"])
    ax.set_yticks(range(0, 13, 2))
    ax.tick_params(axis="x", which="minor", length=1.8, width=0.45, color=RULE)
    ax.grid(axis="y")
    return fig


def sustained_discharge(duration_h, minimum_kw, mean_kw):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.113, right=0.957, bottom=0.208, top=0.832)
    lower_rate = (minimum_kw - IMPORT_CAP_KW) / DISCHARGE_EFFICIENCY
    actual_kwh = (mean_kw - IMPORT_CAP_KW) * duration_h / DISCHARGE_EFFICIENCY

    ax.plot([0, duration_h], [0, lower_rate * duration_h], color=BLUE,
            linewidth=1.55, label="Lower bound from minimum load", zorder=3)
    ax.plot(duration_h, actual_kwh, marker="D", linestyle="none", markersize=5.6,
            color=VERMILION, label="Required for measured load", zorder=5)
    ax.annotate(f"{actual_kwh:.3f} kWh at {duration_h:.2f} h", (duration_h, actual_kwh),
                xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                color=VERMILION)

    for modules, label, label_x, align in (
        (1, "1 module", 34.6, "right"),
        (5, "5 modules", 0.6, "left"),
    ):
        capacity = modules * MODULE_KWH
        hours = capacity / lower_rate
        ax.axhline(capacity, linewidth=0.7, linestyle=(0, (4, 3)), color=RULE)
        ax.vlines(hours, 0, capacity, linewidth=0.65, linestyle=(0, (2, 3)), color=RULE)
        ax.plot(hours, capacity, "o", ms=4.4, mfc="white", mec=BLUE, mew=0.9, zorder=4)
        ax.annotate(f"{label} ({capacity:.3f} kWh)", (label_x, capacity),
                    xytext=(0, 4), textcoords="offset points", color=MUTED,
                    ha=align, va="bottom")
        ax.annotate(f"{hours:.2f} h", (hours, capacity), xytext=(5, -5),
                    textcoords="offset points", ha="left", va="top", color=BLUE)

    ax.set(xlim=(0, 35), ylim=(0, 34.5),
           xlabel="Continuous operating time (h)",
           ylabel="Required usable capacity (kWh)")
    ax.set_xticks(range(0, 36, 5))
    ax.set_yticks(range(0, 33, 8))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncols=2,
              borderaxespad=0, handlelength=2, columnspacing=1.6)
    return fig


def discharge_power_comparison(counts65, counts100):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.321, right=0.951, bottom=0.208, top=0.825)
    rows = np.arange(3, -1, -1)
    labels = [
        "Discharge power sets\nthe minimum import cap",
        "Energy shortfall\nBlock means",
        "Energy shortfall\nEfficiency-scaled lossless estimate",
        "Energy shortfall\nFixed or adaptive summaries\n(each method)",
    ]
    ax.hlines(rows, 0, 36, color=GRID, linewidth=0.65, zorder=1)
    for y, first, second in zip(rows, counts65, counts100):
        ax.hlines(y, min(first, second), max(first, second),
                  color=RULE, linewidth=1.6, zorder=2)

    ax.plot(counts65, rows, marker="o", linestyle="none", ms=6.6, mew=1.05,
            mfc="white", mec=BLUE, label="65% of peak–mean gap", zorder=3)
    ax.plot(counts100, rows, marker="D", linestyle="none", ms=4.5, mew=0,
            color=VERMILION, label="100% of peak–mean gap", zorder=4)
    for y, first, second in zip(rows, counts65, counts100):
        if first == second:
            ax.annotate(f"{first} / {second}", (first, y), xytext=(0, 6),
                        textcoords="offset points", ha="center", va="bottom")
        else:
            for x, color in ((first, BLUE), (second, VERMILION)):
                ax.annotate(str(x), (x, y), xytext=(0, 6), textcoords="offset points",
                            ha="center", va="bottom", color=color)

    ax.set(xlim=(-1.35, 37.35), ylim=(-0.45, 3.59),
           xlabel="Number of cases (out of 36)")
    ax.set_xticks(range(0, 37, 6))
    ax.set_yticks(rows, labels, multialignment="right")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncols=2,
              borderaxespad=0, handlelength=1.35, columnspacing=1.6)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=int, nargs="+", choices=(2, 3, 4),
                        default=[2, 3, 4], help="Figure numbers (default: all)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--from-runs", action="store_true",
                        help="Read individual experiment outputs under runs/")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    def source(result, run):
        path = ROOT / "runs" / run if args.from_runs else ROOT / "results" / result
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See README.md for the run order.")
        return path

    for number in dict.fromkeys(args.figures):
        if number == 2:
            path = source("periods.csv", "DC9/2A/mean_peak_segments.csv")
            fig = underbuy_sensitivity(read_widths(path))
        elif number == 3:
            path = source("full_traces.json", "DC8/result.json")
            fig = sustained_discharge(*read_discharge(path))
        else:
            ids65, counts65 = read_counts(source("discharge_65.json", "DC6/result.json"))
            ids100, counts100 = read_counts(source("discharge_100.json", "DC6/power_headroom_result.json"))
            if ids65 != ids100:
                raise ValueError("Discharge ratings must cover the same 36 cases")
            fig = discharge_power_comparison(counts65, counts100)

        stem = args.output_dir / f"Figure_{number}_redrawn"
        fig.savefig(stem.with_suffix(".pdf"))
        fig.savefig(stem.with_suffix(".png"), dpi=600)
        plt.close(fig)
        print(f"Saved {stem}.pdf and .png")


if __name__ == "__main__":
    main()
