# Rebuilding the two editions

Open [the local index](../docs/index.html) in a browser from a clone. Both pages contain their own styles, scripts, plots and tables. Opening the documents and using the reader CLI requires no training environment.

From the repository root use Python 3.11 or 3.12. The technical report builds with the standard library. The lab report also needs Python-Markdown to render the note appendices.

```sh
python3 -m venv .venv-reports
.venv-reports/bin/python -m pip install -r reporting/requirements.txt
.venv-reports/bin/python -m reporting.report.build
.venv-reports/bin/python -m reporting.lab.build
git diff --exit-code -- docs/
```

The first command creates a separate environment. On Windows use `.venv-reports\Scripts\python.exe`. With an existing environment that has Markdown installed, run both modules directly. The report tests can run with `python3 -m unittest discover -s tests -p test_reports.py` without Markdown. The full training and analysis test suite is described in the [repository README](../README.md).

| Path | Purpose |
|---|---|
| [report](report/) | Technical report by topic. The evidence links point to the original measurement revision. |
| [lab](lab/) | Chronological account. The builder lists the chapter order, anchors and appendix files. The 8B experiments preceded the 32-GPU extension. |
| [common](common/) | Inline SVG graphics, chart data tables and source readers. |
| [experiment tables](../notes/EXPERIMENT_TABLES.md) | Setup, dated estimates, capacity observations and intermediate results. |
| [timing samples](../data/step_times.json) | Retained rank-zero step times for the small-batch plot. |
| [reader](../analysis/reader.py) | Standard-library lookup by topic, test, figure and exact run ID. |

Each build reads this checkout and writes one file, `docs/report/index.html` or `docs/lab/index.html`. Edit the source fragments, then rebuild. The lab appendix embeds the public notes with operational context omitted. The dated forecast log is available separately in [PREDICTIONS.md](../notes/PREDICTIONS.md). Use [DATA.md](../DATA.md) to check which underlying analysis tables can be regenerated. Neither HTML build retrains a model or needs raw profiler traces.
