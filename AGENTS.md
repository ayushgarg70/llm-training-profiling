# Answering questions about the training experiments

Start with [GUIDE.md](GUIDE.md) for the experiment map and worked examples. Use [CLAIMS.md](CLAIMS.md) for the main comparisons and [DATA.md](DATA.md) for fields and regeneration limits. The two reports cover the same experiments.

## Find a passage or measurement

Run these commands from the repository root with Python 3.11 or 3.12. Reading the reports requires no package installation, network access or GPU.

```sh
python3 -m analysis.reader --list
python3 -m analysis.reader --search "60.8"
python3 -m analysis.reader --section report:fp8
python3 -m analysis.reader --section lab:t10
python3 -m analysis.reader --figure lab:fp8headsteps
python3 -m analysis.reader --run s8-fp8-head-chead-flex-b4-r1
```

The search covers both main texts and plot tables. For appendices, search `notes/*.md` and `data/runs.csv` directly. Use the HTML anchors printed by the tool for citations. The source fragments live in `reporting/{report,lab}/content/`. See [reporting/README.md](reporting/README.md) for builds.

## Check an answer

- Cite a report section and the source note, run IDs or profile keys supporting the result. State the model, GPU count, local batch, sequence length, configuration and comparison baseline where relevant.
- Use the timed runs in `data/runs.csv` for step time and throughput. Keep profiles separate. Directories and repeat aggregation differ by test. Follow the generator in `analysis/` or the aggregation section of the guide.
- For one-GPU kernel times use `data/breakdowns/aligned/`. Five historical top-level S1 files misclassify matrix work. For exposure, identify whether the result is the rank mean, minimum or maximum. Waiting can inflate it.
- Identify FP8 recipes by the run key and verified layer counts. Compare T9 and T10 to their own same-device BF16 controls. Keep loss checks separate from throughput runs. Across layouts a common seed can still produce different initial weights.
- Distinguish a dated forecast, a measurement, a derived estimate and an unresolved cause. Give the arithmetic and units. State when the evidence cannot answer the question. The public data lacks the full traces and most per-step series.
- For a reading question use the checked-in evidence. Launch scripts start training jobs. Scratch output from partial regenerations must stay separate from the published notes.
