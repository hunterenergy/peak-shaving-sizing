# Peak shaving in data centers

Use Python 3.13 on a CPU. The input power traces are included. From the repository root, run

```sh
python -m pip install numpy==2.3.5 scipy==1.16.3 numba==0.62.1
python reproduce.py
```

The script writes the sizing checks, replay results and sensitivity tables to `results/`. See [data sources](DATA_SOURCES.txt) for provenance and licenses.
