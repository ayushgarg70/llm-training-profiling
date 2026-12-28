"""Exercise the real block scripts with local stubs, without renting a GPU."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def executable(path, body):
    path.write_text("#!/bin/bash\n" + body + "\n")
    path.chmod(0o755)


@pytest.fixture
def run_blocks(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for name in ("chain.sh", "lib.sh", "s1.sh"):
        shutil.copy(Path(__file__).resolve().parents[1] / "runs" / name, runs)
    (tmp_path / "launch").mkdir()
    (tmp_path / ".venv/bin").mkdir(parents=True)
    executable(tmp_path / ".venv/bin/python", 'echo "$@" >> recorded')
    executable(tmp_path / "launch/run.sh", """
echo "$@" >> launches
if [[ "${!#}" == "$FAIL_BATCH" ]]; then
    echo "$ERROR" >&2
    exit 1
fi
""")
    executable(tmp_path / "ps", "exit 0")

    def run(*blocks, **extra):
        env = dict(PATH=f"{tmp_path}:/bin:/usr/bin", SESSION="s1", **extra)
        return subprocess.run([runs / "chain.sh", *blocks], cwd=tmp_path, env=env).returncode

    return run


def test_chain_stops_on_failure(run_blocks, tmp_path):
    assert run_blocks("invalid", "t1") != 0
    progress = (tmp_path / "logs/s1_progress.log").read_text()
    assert "FAILED invalid" in progress and "ALL_DONE" not in progress
    assert not (tmp_path / "launches").exists()


@pytest.mark.parametrize("batch,error,ok", [
    ("1", "CUDA out of memory", False),
    ("4", "network failure", False),
    ("4", "CUDA out of memory", True),
])
def test_memory_sweep_stops_on_failed_warmup(run_blocks, tmp_path, batch, error, ok):
    rc = run_blocks("mem", FAIL_BATCH=batch, ERROR=error)
    assert (rc == 0) == ok
    assert len((tmp_path / "launches").read_text().splitlines()) == (1 if batch == "1" else 5)
    if batch == "1":
        assert not (tmp_path / "recorded").exists()
    else:
        assert len((tmp_path / "recorded").read_text().splitlines()) == 2


def test_matched_controls(run_blocks, tmp_path):
    assert run_blocks("controls", CONTROL_STEP="compile", TP_ATTN="flex") == 0
    launches = (tmp_path / "launches").read_text().splitlines()
    assert len(launches) == 36
    for i, tokens in enumerate((512, 1024, 2048, 4096, 8192, 16384)):
        seq = min(tokens, 1024)
        for r in range(3):
            line = launches[6*i + 2*r + 1]
            assert f"llama1b_compile" in line
            assert f"s1-control-compile-flex-s{seq}-t{tokens}-r{r+1}" in line
            assert f"--training.seq_len {seq} --training.local_batch_size {tokens//seq}" in line


def test_expired_session_stops_before_training(run_blocks, tmp_path):
    executable(tmp_path / "timeout", "exit 10")
    assert run_blocks("t1", STOP_AT="1000") == 124
    assert not (tmp_path / "launches").exists()


def test_t0a_and_invalid_controls(run_blocks, tmp_path):
    assert run_blocks("t0a") == 0
    assert "bench.ceilings --output data/ceilings/s1-t0a.json" in (tmp_path / "recorded").read_text()
    assert run_blocks("controls", CONTROL_TOKENS="2000") != 0
    assert run_blocks("controls", NGPU="8") != 0
    assert not (tmp_path / "launches").exists()


def test_resume_skips_prior_runs_and_preserves_logs(run_blocks, tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "logs").mkdir()
    original = tmp_path / "logs/s1_progress.log"
    original.write_text("first pilot")
    ids = [f"s1-control-baseline-flex-s1024-t{t}-r{r}" for t in (1024, 2048) for r in (1, 2, 3)]
    ids.append("t2-attn-flex-b4-r1")
    (tmp_path / "data/runs.csv").write_text("run_id,model\n" + "".join(f"{run},1B\n" for run in ids))
    assert run_blocks("controls", "batch", "backend", B="4", LOG_DIR="logs/s1-followup") == 0
    recorded = (tmp_path / "recorded").read_text().splitlines()
    assert len(recorded) == 12 + 3 + 1
    assert not any(run in line for line in recorded for run in ids)
    assert "t2-attn-flex-b4-r2" in recorded[-1]
    assert original.read_text() == "first pilot"
    assert (tmp_path / "logs/s1-followup/s1_progress.log").exists()


def test_trace_single_recipe_resume(run_blocks, tmp_path):
    folder = tmp_path / "traces/s1-compile-flex-b4/iteration_35"
    folder.mkdir(parents=True)
    (folder / "rank0_trace.json.gz").write_bytes(b"placeholder")
    assert run_blocks("trace", TRACE_STEPS="compile") == 0
    assert "--expected-steps 3 --run-id s1-compile-flex-b4" in (tmp_path / "recorded").read_text()
    assert run_blocks("trace", TRACE_STEPS="invalid") != 0
    assert not (tmp_path / "launches").exists()


def test_refuse_when_process_list_unavailable(run_blocks, tmp_path):
    executable(tmp_path / "ps", "exit 1")
    assert run_blocks("t1") != 0
    assert not (tmp_path / "launches").exists()


def test_varlen_uses_isolated_fa3(run_blocks, tmp_path):
    assert run_blocks("backend", TP_ATTN="varlen") != 0
    assert not (tmp_path / "launches").exists()
    (tmp_path / ".venv-fa3/bin").mkdir(parents=True)
    executable(tmp_path / ".venv-fa3/bin/torchrun", "exit 1")
    executable(tmp_path / "launch/run.sh", 'echo "$RUN_VENV" >> envs')
    assert run_blocks("backend", TP_ATTN="varlen") == 0
    assert (tmp_path / "envs").read_text().splitlines() == [".venv-fa3"] * 4
