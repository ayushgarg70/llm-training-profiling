from pathlib import Path

from analysis.layout_report import LAYOUTS, frozen, number, render


def test_frozen_forecast_is_read_from_the_predictions_file():
    f = frozen(Path("notes/PREDICTIONS.md"))
    assert set(f) >= {"Layout", "Stages x micro-batches", "Sequence length", "One sequence of", "Kind of GPU time"}
    steps = {r["Layout"]: number(r["Step (ms)"]) for r in f["Layout"]}
    assert steps == {"16 shards": 566, "2 replicas of 8 shards": 639, "2 shards of 8 tensor-parallel": 668,
                     "4 shards of 4 tensor-parallel": 588, "8 shards of 2 tensor-parallel": 564}
    assert set(LAYOUTS.values()) == set(steps)
    assert [number(r["Against 16 shards, no pipeline"]) for r in f["Stages x micro-batches"]] == [0.68, 0.82, 0.92, 0.57, 0.72]
    assert [number(r["Step (ms)"]) for r in f["Sequence length"]] == [310, 330, 370, 450, 610]


def test_report_matches_the_committed_one():
    text = "\n".join(render())
    assert text + "\n" == Path("notes/LAYOUTS.md").read_text()
    assert "| 16 shards | 516.6 / 517.2 | 566 | -8.7% |" in text and "nan" not in text
