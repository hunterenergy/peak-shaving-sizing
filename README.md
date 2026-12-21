# Peak shaving in data centers

Experiments for *Sizing inverters and batteries for data center peak shaving without storing the full load trace*.

How much of a one-second load trace does a meter need to keep? These experiments compare the inverter model and battery module count selected from the original readings, block averages and compact summaries. Replay tests check whether the chosen equipment can keep grid imports within the cap.

## Run everything

Use Python 3.13 on a CPU. The repository includes the input traces. See [Data sources](DATA_SOURCES.txt) for measurement details, preprocessing and licenses.

From the repository root, run

```sh
python -m pip install numpy==2.3.5 scipy==1.16.3 numba==0.62.1
python reproduce.py
```

Start with `results/summary.json`. The measured peak and five or six capacity values reproduce the inverter and module count in all three tests. In Aalborg, all methods agree in the 65 tests at preset caps. Scanning the gaps between feasibility thresholds reveals undersizing in 12 of 13 periods.

## Reproduce Figures 2–4

[redraw_figures.py](redraw_figures.py) reads the CSV and JSON files included in `results/`. You can plot all three figures without rerunning the experiments. From the repository root, use Python 3.13 and run

```sh
python -m pip install numpy==2.3.5 matplotlib==3.10.6
python redraw_figures.py
```

Each figure is saved in `figures/` as a vector PDF and a 600 dpi PNG, for example `Figure_2_redrawn.pdf`. Install Times New Roman to match the original lettering. Otherwise the script uses STIXGeneral.

| Figure | Run just this figure | Inputs in `results/` |
| --- | --- | --- |
| 2 · Battery undersizing across Aalborg periods | `python redraw_figures.py --figures 2` | `periods.csv` |
| 3 · Continuous discharge at a 2.30 kW cap | `python redraw_figures.py --figures 3` | `full_traces.json` |
| 4 · Discharge limits across 36 paired cases | `python redraw_figures.py --figures 4` | `discharge_65.json`, `discharge_100.json` |

After `python reproduce.py`, run the same plotting commands to use the refreshed results. If you ran individual experiments below, add `--from-runs` to read their outputs directly. Figure 2 needs DC9, Figure 3 needs DC8 and Figure 4 needs both DC6 runs. For example, `python redraw_figures.py --figures 4 --from-runs` plots the two DC6 runs.

## Run individual experiments

Use a clean copy and run the commands from the repository root. **DC6, DC7 and DC8 can run independently. Run DC8 → DC9 → DC10 in order** for the Aalborg sensitivity analysis. DC5 supplies shared functions.

Individual runs write to `runs/` and refuse to overwrite existing results. To rerun everything, `python reproduce.py` uses a fresh temporary directory and refreshes `results/`.

### DC6 · Discharge power and battery capacity (Fig. 4)

Set the discharge limit to 65% and then 100% of the gap between peak and mean load on the B200 and SweetSpot traces. Each command tests 36 combinations of trace, usable capacity and charging power.

```sh
python -B runs/DC6/replay.py runs/DC6/serving_source.zip runs/DC6/sweetspot_source.zip --output runs/DC6/result.json
python -B runs/DC6/replay.py runs/DC6/serving_source.zip runs/DC6/sweetspot_source.zip --release-power-floor --output runs/DC6/power_headroom_result.json
```

The full run saves these comparisons as `results/discharge_65.json` and `results/discharge_100.json`.

### DC7 · Recover the equipment choice from a summary (Table 7)

Select equipment for the H200 and Aalborg records. The second command checks the selections against the full traces, tests the spare capacity condition and prints the retained values.

```sh
python -B runs/DC7/select_storage.py runs/DC7/mlperf_source.zip runs/DC7/aau_source.zip --output runs/DC7/result.json
python -B -c "import json, reproduce; from pathlib import Path; data = json.loads(Path('runs/DC7/result.json').read_text(encoding='utf-8')); print(json.dumps(reproduce.compare_summaries(data), indent=2))"
```

Look for `retained_values` of 6, 6 and 7. The full run saves the detailed cases in `results/storage_sizing.json` and the three checks under `exact_summaries` in `results/summary.json`.

### DC8 · Peak capture, observation length and import caps (Tables 4 and 6, Fig. 3)

Run both commands in order. The first replays the full server logs and the continuous Aalborg periods. The second adds equipment thresholds and the intervals where selections differ to the same JSON file.

```sh
python -B runs/DC8/full_cycle.py runs/DC8/aau_full_power.npz --output runs/DC8/result.json
python -B runs/DC8/full_cycle.py runs/DC8/aau_full_power.npz --output runs/DC8/result.json --boundaries
```

The full run saves `results/full_traces.json`. Use `external_complete_ac_logs` for the B200 replay, `continuous_intervals` for the 32.85 h discharge and `boundaries` for the 24.70 h Aalborg case.

### DC9 · Five-minute averages with the measured peak (Table 5 and Fig. 2)

Complete both DC8 commands first. This test compares one-module thresholds across all 13 Aalborg periods, checks the full catalog and replays the midpoint of each undersizing interval.

```sh
python -B runs/DC9/2A/mean_peak_segments.py
```

Open `runs/DC9/2A/mean_peak_segments.csv` or `results/periods.csv` after a full run. For S01, `underbuy_width_w` is 1.201 W. The replay in `catalog_subintervals_json` reports 127 seconds above the cap.

### DC10 · Battery sensitivity (Table 8)

Run DC9 first. The script tests all nine combinations of minimum state of charge (10%, 20%, 30%) and one-way efficiency (0.85, 0.90, 0.95). Each setting applies to all 13 periods.

```sh
python -B runs/DC10/2A/soc_efficiency.py
```

The 117 cases are in `runs/DC10/2A/soc_efficiency_periods.csv` or `results/sensitivity.csv` after a full run. Include zero widths when computing the median for each setting.
