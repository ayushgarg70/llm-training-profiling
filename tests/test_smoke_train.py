"""End-to-end on the CPU: the tiny model trains through TorchTitan with our loader, recipes and timing."""

import json

import numpy as np
import pytest

from bench import record
from configs import recipes
from harness.data import PackedTokens, load_shards, sequence_index

STEPS = 30


def test_tiny_model_learns_and_is_timed(tmp_path, single_process_env):
    # A stream with an exact rule (next = current + 7 mod 97), so the loss has to fall fast.
    shards = tmp_path / "shards"
    shards.mkdir()
    ((np.arange(200_000, dtype=np.uint32) * 7) % 97).tofile(shards / "00000.bin")

    config = recipes.tiny()
    config.dataloader.dataset, config.dataloader.dataset_path = "shards", str(shards)
    config.training.seq_len, config.training.local_batch_size, config.training.steps = 64, 4, STEPS
    config.optimizer.param_groups[0].optimizer_kwargs["lr"] = 3e-3
    config.lr_scheduler.warmup_steps = 2
    config.dump_folder, config.run_id, config.record_loss = str(tmp_path / "out"), "smoke", True
    config.metrics.log_freq = 10

    trainer = config.build()
    try:
        trainer.train()
    finally:
        trainer.close()

    timing = json.loads((tmp_path / "out" / "timing" / "smoke_rank0.json").read_text())
    assert len(timing["step_ms"]) == len(timing["data_wait_ms"]) == len(timing["loss_this_rank"]) == STEPS
    assert all(ms > 0 for ms in timing["step_ms"])
    assert timing["tokens_per_step_this_rank"] == 64 * 4
    losses = timing["loss_this_rank"]
    assert np.isfinite(losses).all()
    assert losses[0] > 7.0  # about ln(2048) = 7.6 before any learning
    assert np.mean(losses[-5:]) < 0.5 * losses[0]

    # ...and the run becomes exactly one row of the results CSV.
    csv_path = tmp_path / "runs.csv"
    args = ["--run-id", "smoke", "--experiment", "local", "--dump-folder", str(tmp_path / "out"), "--csv", str(csv_path), "--discard", "5", "--min-steps", "20"]
    row = record.main(args)
    assert (row["model"], row["gpus"], row["attention"], row["act_ckpt"], row["cuda_graphs"]) == ("debugmodel", 1, "ScaledDotProductAttention", "none", False)
    assert (row["steps_timed"], row["global_batch_tokens"], row["optimizer_impl"], row["data"]) == (25, 256, "foreach", "shards")
    assert row["step_ms_p10"] <= row["step_ms_median"] <= row["step_ms_p90"]
    assert row["tokens_per_s_per_gpu"] == pytest.approx(256 / (row["step_ms_median"] / 1e3), rel=1e-3)
    assert row["mfu_bf16"] == "" and row["torchtitan"] == "0.3.0"
    assert row["final_loss"] == pytest.approx(np.mean(losses[-20:]), abs=1e-4)
    assert record.existing_rows(csv_path)[0]["run_id"] == "smoke"
    with pytest.raises(ValueError, match="already in"):
        record.main(args)
    with pytest.raises(ValueError, match="only 0 steps left"):
        record.summarize(record.load_ranks(tmp_path / "out", "smoke"), discard=30, min_steps=50)

    # The run's own account of what it was: no FP8 layer, the compiler setting off.
    assert timing["linear_layers"] > 0 and (timing["float8_layers"], timing["emulate_precision_casts"]) == (0, False)
    # An FP8 control (T9) becomes a row only if that account matches what the run list meant.
    path = tmp_path / "out" / "timing" / "control_rank0.json"
    as_if = dict(timing, run_id="control", clock="cuda_event", linear_layers=81, float8_layers=33, emulate_precision_casts=True)
    path.write_text(json.dumps(as_if))
    control = ["--run-id", "control", "--experiment", "T9", "--dump-folder", str(tmp_path / "out"), "--csv", str(csv_path), "--discard", "5", "--min-steps", "20"]
    with pytest.raises(ValueError, match="State the FP8 layer count"):
        record.main(control)
    with pytest.raises(ValueError, match="had 33 FP8 layers of 81 and precision casts on"):
        record.main(control + ["--float8-layers", "81", "--precision-casts", "on"])
    with pytest.raises(ValueError, match="had 33 FP8 layers"):
        record.main(control + ["--float8-layers", "33", "--precision-casts", "off"])
    with pytest.raises(ValueError, match="had 33 FP8 layers"):
        record.main(["--what-ran", str(path), "--float8-layers", "0", "--precision-casts", "on"])
    assert record.main(["--what-ran", str(path), "--float8-layers", "33", "--precision-casts", "on"]) == {}
    assert [r["run_id"] for r in record.existing_rows(csv_path)] == ["smoke"]   # nothing recorded by any of those
    row = record.main(control + ["--float8-layers", "33", "--precision-casts", "on", "--notes", "loss run"])
    assert row["notes"] == "loss run; float8_layers=33/81 precision_casts=on" and row["experiment"] == "T9"


def test_sequence_order_does_not_depend_on_the_gpu_count():
    # 8 sequences per step: one rank reading 8, or four ranks reading 2 each, see the same sequences.
    one = [sequence_index(i, 8, 0, 1) for i in range(24)]
    four = sorted(sequence_index(i, 2, r, 4) for r in range(4) for i in range(6))
    assert one == four == list(range(24))
    step2 = sorted(sequence_index(i, 2, r, 4) for r in range(4) for i in (4, 5))
    assert step2 == list(range(16, 24))


def test_packed_tokens_inputs_and_labels(tmp_path):
    np.arange(1000, dtype=np.uint32).tofile(tmp_path / "a.bin")
    np.arange(1000, 2000, dtype=np.uint32).tofile(tmp_path / "b.bin")
    tokens = load_shards(tmp_path)
    assert len(tokens) == 2000 and tokens[1000] == 1000
    ds = PackedTokens(tokens=tokens, vocab_size=0, seed=0, seq_len=10, local_batch=2, rank=1, world=2)
    it = iter(ds)
    (first, labels) = next(it)
    assert first["input"].tolist() == list(range(20, 30))  # rank 1 starts after rank 0's two sequences
    assert labels.tolist() == list(range(21, 31))
    assert first["positions"].tolist() == list(range(10))
    next(it)
    third, _ = next(it)
    assert third["input"][0].item() == 60  # step 2 of rank 1: sequences 6 and 7
    assert ds.state_dict() == {"sample": 3}


def test_synthetic_tokens_are_reproducible():
    make = lambda: PackedTokens(tokens=None, vocab_size=500, seed=3, seq_len=16, local_batch=2, rank=0, world=1)
    a, b = next(iter(make())), next(iter(make()))
    assert a[0]["input"].tolist() == b[0]["input"].tolist()
    assert a[0]["input"][1:].tolist() == a[1][:-1].tolist()
    assert int(a[0]["input"].max()) < 500
