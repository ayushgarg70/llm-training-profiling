"""The FP8 controls (experiment T9, runs/s7.sh): which layers each recipe converts, and the run list. No GPU."""
import ast
import collections
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import torch

from analysis import fp8_cost
from analysis.predict import LLAMA_1B, LLAMA_8B
from configs import recipes

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ("t0a", "anchors", "filter", "casts", "trace", "loss", "where")


def stub(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + body + "\n")
    path.chmod(0o755)


def converted(flavor, filter_fqns):
    """Shapes of the layers TorchTitan's converter turns into FP8 ones (emulated: this machine has no such GPU)."""
    from torchtitan.components.quantization.float8 import Float8Linear, Float8LinearConverter
    from torchtitan.models.llama3 import model_registry

    converter = Float8LinearConverter.Config(recipe_name="rowwise", filter_fqns=filter_fqns, emulate=True, model_compile_enabled=False)
    spec = model_registry(flavor, attn_backend="flex", converters=[converter])
    return collections.Counter((c.in_features, c.out_features) for _, c, *_ in spec.model.traverse(Float8Linear.Config))


def test_size_filter_keeps_the_layers_torchao_would():
    skip = recipes.fp8_small_layers("1B")
    assert len(skip) == 48 and collections.Counter(name.split(".")[-1] for name in skip) == {"wqkv": 16, "wo": 16, "w2": 16}
    assert recipes.fp8_small_layers("8B") == []
    # The same split as the arithmetic note's, layer type by layer type.
    for model, names in ((LLAMA_1B, skip), (LLAMA_8B, [])):
        assert sum(count for _, k, n, count in fp8_cost.linears(model) if fp8_cost.skipped_by_filter(k, n)) == len(names)
    before = torch._inductor.config.emulate_precision_casts   # building the rowwise converter switches it on
    try:
        assert converted("1B", []) == {(2048, 3072): 16, (2048, 2048): 16, (2048, 8192): 32, (8192, 2048): 16, (2048, 128256): 1}
        assert converted("1B", skip) == {(2048, 8192): 32, (2048, 128256): 1}
        assert sum(converted("8B", []).values()) == 161
        # TorchTitan v0.3.0's own switch for the filter converts nothing: torchao's function is handed a config,
        # not a layer, and rejects every one. If this starts failing, the switch was fixed and the recipe can use it.
        assert converted("1B", ["auto_filter_small_kn"]) == {} and converted("8B", ["auto_filter_small_kn"]) == {}
        # The three splits added during the session: the head alone, everything but the head, the filter's complement.
        import inspect
        import re
        source = inspect.getsource(recipes)
        skips = {n: ast.literal_eval(re.search(r"def llama1b_fp8_%s\(.*?fp8_skip=(\(.*?\))\)" % n, source, re.S).group(1)) for n in ("head", "nohead", "small")}
        assert converted("1B", skips["head"]) == {(2048, 128256): 1}
        assert converted("1B", skips["nohead"]) == {(2048, 3072): 16, (2048, 2048): 16, (2048, 8192): 32, (8192, 2048): 16}
        assert converted("1B", skips["small"]) == {(2048, 3072): 16, (2048, 2048): 16, (8192, 2048): 16}
    finally:
        torch._inductor.config.emulate_precision_casts = before


def test_compiler_setting_recipe_changes_only_that():
    before = torch._inductor.config.emulate_precision_casts
    try:
        torch._inductor.config.emulate_precision_casts = False
        plain = recipes.llama1b_compile()
        assert torch._inductor.config.emulate_precision_casts is False
        casts = recipes.llama1b_compile_casts()
        assert torch._inductor.config.emulate_precision_casts is True
        # Everything but the model's own description, which holds freshly built objects in both.
        rest = lambda config: {k: v for k, v in config.to_dict().items() if k != "model_spec"}
        assert rest(casts) == rest(plain) and casts.model_spec.flavor == plain.model_spec.flavor == "1B"
        assert casts.compile.enable and casts.optimizer.implementation == "fused"
    finally:
        torch._inductor.config.emulate_precision_casts = before


def test_stage7_run_list(tmp_path):
    """Dry run of every block: 21 timed rows, six profiles, five loss runs, each checked against what it means."""
    (tmp_path/"runs").mkdir()
    for name in ("s7.sh", "lib.sh"):
        shutil.copy(ROOT/"runs"/name, tmp_path/"runs")
    stub(tmp_path/"launch/run.sh", """echo "$NGPU|$@" >> launches
dump=; args=("$@")
for ((i = 0; i < $#; i++)); do case "${args[$i]}" in --dump_folder) dump=${args[$((i + 1))]} ;; esac; done
if [[ "$*" == *--profiler.enable_profiling* ]]; then
    dir="$dump/profiling/traces/iteration_35"; mkdir -p "$dir"; echo test > "$dir/rank0_trace.json.gz"
fi""")
    stub(tmp_path/".venv/bin/python", 'echo "$@" >> recorded')
    env = dict(os.environ, STOP_AT="2099999999", RECORD_ARGS="--provider together")
    env.pop("NGPU", None)
    for block in BLOCKS:
        subprocess.run(["bash", "runs/s7.sh", block], cwd=tmp_path, env=env, check=True)
    assert subprocess.run(["bash", "runs/s7.sh", "filter"], cwd=tmp_path, env=dict(env, STOP_AT="1")).returncode == 124
    assert subprocess.run(["bash", "runs/s7.sh", "filter"], cwd=tmp_path, env=dict(env, NGPU="8")).returncode != 0
    launches = [l.split("|", 1) for l in (tmp_path/"launches").read_text().splitlines()]
    assert all(n == "1" and "--training.local_batch_size 4" in args for n, args in launches)
    recorded = (tmp_path/"recorded").read_text().splitlines()
    rows = {l.split("--run-id ")[1].split()[0]: l for l in recorded if "bench.record --run-id" in l}
    meant = {"compile": ("llama1b_compile", 0, "off"), "fp8": ("llama1b_fp8", 81, "on"),
             "fp8-filter": ("llama1b_fp8_filter", 33, "on"), "compile-casts": ("llama1b_compile_casts", 0, "on"),
             "base": ("llama1b_baseline", 0, "off"), "fp8-small": ("llama1b_fp8_small", 48, "on"),
             "fp8-head": ("llama1b_fp8_head", 1, "on"), "fp8-nohead": ("llama1b_fp8_nohead", 80, "on")}
    extra = ("fp8-small", "fp8-head", "fp8-nohead")   # no loss runs for these three
    expected = ({f"s7-{name}-flex-b4-r{r}" for name in meant if name != "base" for r in (1, 2, 3)}
                | {f"s7-{name}-flex-b4-loss" for name in meant if name not in extra})
    assert set(rows) == expected and len(recorded) > len(rows)
    for run, line in rows.items():
        recipe, layers, casts = meant[run[3:].split("-flex-")[0]]
        assert f"--experiment T9 " in line and f"--provider together --float8-layers {layers} --precision-casts {casts}" in line
        timed = [args for _, args in launches if f"--run_id {run} " in args + " "]
        assert len(timed) == 1 and timed[0].startswith(recipe + " ")
        steps = "400" if run.endswith("-loss") else "80"
        assert f"--training.steps {steps} " in timed[0] and ("--record_loss" in timed[0]) == run.endswith("-loss")
        if run.endswith("-loss") and "-base-" not in run:
            assert "--parity-baseline s7-base-flex-b4-loss" in line
    # A warm-up process before every timed run, none before a loss run.
    assert sum("--training.steps 25 " in args for _, args in launches) == 21
    # Six profiles of three steps; each names itself so that its layer count and compiler setting can be checked.
    profiles = [args for _, args in launches if "--profiler.enable_profiling" in args]
    assert len(profiles) == 6 and all("--profiler.profiler_active 3" in p for p in profiles)
    for name in ("compile", "fp8", "fp8-filter", "compile-casts", "fp8-head", "fp8-nohead"):
        recipe, layers, casts = meant[name]
        key = f"s7-{name}-flex-b4"
        assert any(p.startswith(recipe + " ") and f"--run_id {key}-trace" in p for p in profiles)
        assert any(f"--what-ran outputs/trace_{key}/timing/{key}-trace_rank0.json --float8-layers {layers} --precision-casts {casts}" in l for l in recorded)
        assert any(f"analysis.breakdown traces/{key}/iteration_35/rank0_trace.json.gz --expected-steps 3 --run-id {key}" in l for l in recorded)
    # On Nebius spot the run list labels its own rows.
    again = tmp_path/"again"
    shutil.copytree(tmp_path/"runs", again/"runs"); shutil.copytree(tmp_path/"launch", again/"launch"); shutil.copytree(tmp_path/".venv", again/".venv")
    subprocess.run(["bash", "runs/s7.sh", "filter"], cwd=again, env={k: v for k, v in env.items() if k != "RECORD_ARGS"}, check=True)
    assert all("--provider nebius --preemptible --float8-layers 33" in l for l in (again/"recorded").read_text().splitlines())


def test_report_verdicts():
    from analysis.fp8_controls import verdict

    assert verdict(None, 1, 2) == "not measured" and verdict(1.5, 1, 2) == "held"
    assert verdict(1.262, 1.10, 1.21, wrong_low=1.01).startswith("outside")      # past the range on the side with no line
    assert verdict(1.0, 1.10, 1.21, wrong_low=1.01) == "**wrong**" and verdict(62.0, 51, 55, wrong_low=49, wrong_high=57) == "**wrong**"
