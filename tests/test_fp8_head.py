"""The head runs (experiment T10, runs/s8.sh): the output head compiled or not, FP8 with nothing compiled. No GPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import torch

from bench import record
from configs import recipes

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ("anchors", "head", "eager", "trace", "loss")
# name -> recipe, FP8 layers, the compiler setting, head compiled
MEANT = {"compile": ("llama1b_compile", 0, "off", "no"), "fp8-head": ("llama1b_fp8_head", 1, "on", "no"),
         "compile-chead": ("llama1b_compile_chead", 0, "off", "yes"), "fp8-head-chead": ("llama1b_fp8_head_chead", 1, "on", "yes"),
         "fp8-chead": ("llama1b_fp8_chead", 81, "on", "yes"), "fused": ("llama1b_fused", 0, "off", "no"),
         "fp8-blocks-eager": ("llama1b_fp8_blocks_eager", 80, "on", "no"), "base": ("llama1b_baseline", 0, "off", "no")}


def stub(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + body + "\n")
    path.chmod(0o755)


def test_head_recipes_differ_only_in_the_head():
    plain, head = recipes.llama1b_compile(), recipes.llama1b_compile_chead()
    rest = lambda config: {k: v for k, v in config.to_dict().items() if k not in ("model_spec", "compile_head")}
    assert (plain.compile_head, head.compile_head) == (False, True) and rest(plain) == rest(head)
    # FP8 below the compiled rung: nothing compiled, fused optimizer, and the converter is told so.
    import inspect
    source = inspect.getsource(recipes.llama1b_fp8_blocks_eager)
    assert 'ladder("fused", fp8_skip=("lm_head",), fp8_uncompiled=True)' in source
    with pytest.raises(AssertionError):
        recipes.ladder("compile", fp8_uncompiled=True)


def test_head_is_compiled_only_when_asked_and_the_run_says_so(tmp_path, single_process_env):
    import numpy as np
    shards = tmp_path / "shards"
    shards.mkdir()
    ((np.arange(100_000, dtype=np.uint32) * 7) % 97).tofile(shards / "00000.bin")
    seen = {}
    for name, head in (("plain", False), ("head", True)):
        config = recipes.tiny()
        config.dataloader.dataset, config.dataloader.dataset_path = "shards", str(shards)
        config.training.seq_len, config.training.steps = 64, 6
        config.compile.enable, config.compile.backend, config.compile_head = True, "aot_eager", head
        config.dump_folder, config.run_id, config.record_loss = str(tmp_path / name), name, True
        trainer = config.build()
        try:
            trainer.train()
        finally:
            trainer.close()
        seen[name] = json.loads((tmp_path / name / "timing" / f"{name}_rank0.json").read_text())
    assert (seen["plain"]["head_compiled"], seen["head"]["head_compiled"]) == (False, True)
    assert seen["plain"]["loss_this_rank"] == pytest.approx(seen["head"]["loss_this_rank"], rel=1e-5)   # the same arithmetic
    config = recipes.tiny()
    config.compile_head = True
    with pytest.raises(ValueError, match="needs compile.enable"):
        config.build()

    # A T10 row is recorded only if the run's own account matches all three things the run list meant.
    path = tmp_path / "head" / "timing" / "control_rank0.json"
    path.write_text(json.dumps(dict(seen["head"], run_id="control", clock="cuda_event", linear_layers=81, float8_layers=1, emulate_precision_casts=True)))
    args = ["--run-id", "control", "--experiment", "T10", "--dump-folder", str(tmp_path / "head"), "--csv", str(tmp_path / "runs.csv"), "--discard", "1", "--min-steps", "3",
            "--float8-layers", "1", "--precision-casts", "on"]
    with pytest.raises(ValueError, match="State whether the output head was compiled"):
        record.main(args)
    with pytest.raises(ValueError, match="output head was compiled: yes; expected no"):
        record.main(args + ["--head-compiled", "no"])
    with pytest.raises(ValueError, match="belongs to T10"):
        record.main([a if a != "T10" else "T9" for a in args] + ["--head-compiled", "yes"])
    assert record.main(["--what-ran", str(path), "--float8-layers", "1", "--precision-casts", "on", "--head-compiled", "yes"]) == {}
    row = record.main(args + ["--head-compiled", "yes"])
    assert row["notes"] == "float8_layers=1/81 precision_casts=on head_compiled=yes" and row["experiment"] == "T10"


def test_stage8_run_list(tmp_path):
    """Dry run of every block: 21 timed rows, five profiles, four loss runs, each checked against what its name means."""
    (tmp_path/"runs").mkdir()
    for name in ("s8.sh", "lib.sh"):
        shutil.copy(ROOT/"runs"/name, tmp_path/"runs")
    stub(tmp_path/"launch/run.sh", """echo "$NGPU|$@" >> launches
dump=; args=("$@")
for ((i = 0; i < $#; i++)); do case "${args[$i]}" in --dump_folder) dump=${args[$((i + 1))]} ;; esac; done
if [[ "$*" == *--profiler.enable_profiling* ]]; then
    dir="$dump/profiling/traces/iteration_35"; mkdir -p "$dir"; echo test > "$dir/rank0_trace.json.gz"
fi""")
    stub(tmp_path/".venv/bin/python", 'echo "$@" >> recorded')
    env = dict(os.environ, STOP_AT="2099999999")
    env.pop("NGPU", None), env.pop("RECORD_ARGS", None)
    for block in BLOCKS:
        subprocess.run(["bash", "runs/s8.sh", block], cwd=tmp_path, env=env, check=True)
    assert subprocess.run(["bash", "runs/s8.sh", "head"], cwd=tmp_path, env=dict(env, STOP_AT="1")).returncode == 124
    launches = [l.split("|", 1) for l in (tmp_path/"launches").read_text().splitlines()]
    assert all(n == "1" and "--training.local_batch_size 4" in args for n, args in launches)
    recorded = (tmp_path/"recorded").read_text().splitlines()
    rows = {l.split("--run-id ")[1].split()[0]: l for l in recorded if "bench.record --run-id" in l}
    loss = ("base", "fp8-head-chead", "fp8-chead", "compile-chead")
    assert set(rows) == {f"s8-{n}-flex-b4-r{r}" for n in MEANT if n != "base" for r in (1, 2, 3)} | {f"s8-{n}-flex-b4-loss" for n in loss}
    for run, line in rows.items():
        recipe, layers, casts, head = MEANT[run[3:].split("-flex-")[0]]
        assert "--experiment T10 " in line
        assert f"--provider nebius --preemptible --float8-layers {layers} --precision-casts {casts} --head-compiled {head}" in line
        started = [args for _, args in launches if f"--run_id {run} " in args + " "]
        assert len(started) == 1 and started[0].startswith(recipe + " ")
    profiles = [args for _, args in launches if "--profiler.enable_profiling" in args]
    assert len(profiles) == 5 and all("--profiler.profiler_active 3" in p for p in profiles)
    for name in ("fp8-head-chead", "compile-chead", "fp8-chead", "fp8-blocks-eager", "fused"):
        recipe, layers, casts, head = MEANT[name]
        key = f"s8-{name}-flex-b4"
        assert any(p.startswith(recipe + " ") and f"--run_id {key}-trace" in p for p in profiles)
        assert any(f"--what-ran outputs/trace_{key}/timing/{key}-trace_rank0.json --float8-layers {layers} --precision-casts {casts} --head-compiled {head}" in l for l in recorded)
