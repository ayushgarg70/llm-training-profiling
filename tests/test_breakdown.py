"""analysis/breakdown.py on a SYNTHETIC trace: hand-placed kernels with answers worked out by hand.

Nothing here is a measurement. Times are microseconds, as in a real Chrome trace.
"""

import json

import pytest

from analysis import breakdown as bd


def X(cat, name, ts, dur, **args):
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "args": args}


SYNTHETIC = [
    X("user_annotation", "ProfilerStep#7", 0, 1000),
    X("user_annotation", "ProfilerStep#8", 1000, 1000),
    X("user_annotation", "Optimizer.step#AdamW.step", 590, 110),
    # step 7 ----------------------------------------------------------------------------------------
    X("cuda_runtime", "cudaLaunchKernel", 0, 5, correlation=1),
    X("kernel", "cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_bf16_128x128>", 0, 300, correlation=1, stream=7),
    X("kernel", "void sgemm_largek_lds64", 100, 100, correlation=11, stream=9),  # inside the first matmul: counted once
    X("kernel", "flash_fwd_kernel", 300, 200, correlation=2, stream=7),
    X("kernel", "ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>*)", 250, 200, correlation=20, stream=13),  # hidden
    X("kernel", "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL", 500, 100, correlation=21, stream=13),  # exposed
    X("cuda_runtime", "cudaLaunchKernel", 600, 5, correlation=3),  # launched inside Optimizer.step
    X("kernel", "void at::native::vectorized_elementwise_kernel<4, AddcmulFunctor>", 600, 50, correlation=3, stream=7),
    X("cuda_runtime", "cudaLaunchKernel", 700, 5, correlation=4),  # launched after it
    X("kernel", "void at::native::vectorized_elementwise_kernel<4, SiluFunctor>", 700, 50, correlation=4, stream=7),
    X("gpu_memcpy", "Memcpy HtoD (Pinned -> Device)", 750, 10, correlation=5, stream=7),
    # step 8 ----------------------------------------------------------------------------------------
    X("kernel", "cutlass_gemm", 1000, 400, correlation=6, stream=7),
    X("kernel", "ncclDevKernel_AllGather_RING_LL", 1300, 300, correlation=22, stream=13),  # 100 hidden, 200 exposed
    X("kernel", "flash_fwd_kernel", 1100, 100, correlation=7, stream=9),  # a different category on another stream
    X("kernel", "cutlass_gemm", 1950, 100, correlation=8, stream=7),  # runs past the end of the step: clipped
    {"ph": "M", "name": "process_name", "args": {"name": "python"}},
    X("cpu_op", "aten::mm", 0, 300),
]


@pytest.fixture
def trace(tmp_path):
    path = tmp_path / "rank0.json"
    path.write_text(json.dumps({"traceEvents": SYNTHETIC}))
    return path


def test_parts_add_up_to_the_step_and_match_the_hand_calculation(trace):
    result = bd.breakdown(trace)
    assert result["steps"] == 2
    first, second = result["per_step"]

    # Step 7: compute runs during [0,500] + [600,650] + [700,760] = 610 µs.
    assert first["matmul_ms"] == pytest.approx(0.300)
    assert first["attention_ms"] == pytest.approx(0.200)
    assert first["optimizer_ms"] == pytest.approx(0.050)  # launched inside Optimizer.step
    assert first["other_ms"] == pytest.approx(0.050)  # the same kind of kernel launched outside it
    assert first["memcpy_ms"] == pytest.approx(0.010)
    assert first["compute_overlap_folded_ms"] == pytest.approx(0.0)
    assert first["overlapped_comm_ms"] == pytest.approx(0.200)
    assert first["exposed_comm_ms"] == pytest.approx(0.100)
    assert first["idle_ms"] == pytest.approx(0.290)

    # Step 8: matmul [1000,1400] + the clipped [1950,2000]; communication [1300,1600].
    # Compute runs for 450 µs, but matmul (450) and attention (100) overlap by 100: both are scaled by 450/550.
    assert second["matmul_ms"] == pytest.approx(0.450 * 450 / 550)
    assert second["attention_ms"] == pytest.approx(0.100 * 450 / 550)
    assert second["compute_overlap_folded_ms"] == pytest.approx(0.100)
    assert second["overlapped_comm_ms"] == pytest.approx(0.100)
    assert second["exposed_comm_ms"] == pytest.approx(0.200)
    assert second["idle_ms"] == pytest.approx(0.350)

    for step in result["per_step"]:
        parts = sum(step[f"{c}_ms"] for c in bd.COMPUTE) + step["exposed_comm_ms"] + step["idle_ms"]
        assert parts == pytest.approx(step["step_ms"]) == pytest.approx(1.0)

    assert result["mean"]["exposed_comm_ms"] == pytest.approx(0.150)
    assert result["comm_overlap_fraction"] == pytest.approx(0.300 / 0.600)
    assert [k["name"] for k in result["other_kernels"]] == ["void at::native::vectorized_elementwise_kernel<4, SiluFunctor>"]


def test_classification_rules():
    assert bd.classify("ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>*)") == "communication"
    assert bd.classify("void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_bf16_256x128_32x3_nn_align8>") == "matmul"
    assert bd.classify("flash_bwd_dq_dkv_kernel") == "attention"
    assert bd.classify("Memcpy DtoD (Device -> Device)") == "memcpy"
    assert bd.classify("void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor>") == "other"


def test_interval_helpers():
    assert bd.union([(5, 7), (0, 2), (1, 3), (7, 8)]) == [(0, 3), (5, 8)]
    assert bd.intersect([(0, 3), (5, 8)], [(2, 6), (7, 10)]) == [(2, 3), (5, 6), (7, 8)]
    assert bd.clip([(0, 10), (20, 30)], (5, 25)) == [(5, 10), (20, 25)]
    assert bd.length([(0, 3), (5, 8)]) == 6


def test_cli_writes_once_and_a_trace_without_steps_is_refused(trace, tmp_path):
    out = tmp_path / "breakdowns"
    result = bd.main([str(trace), "--run-id", "synthetic", "--out", str(out)])
    assert json.loads((out / "synthetic.rank0.json").read_text())["mean"] == result["mean"]
    with pytest.raises(SystemExit, match="not overwritten"):
        bd.main([str(trace), "--run-id", "synthetic", "--out", str(out)])
    # TorchTitan writes gzipped traces
    import gzip

    zipped = tmp_path / "rank1_trace.json.gz"
    zipped.write_bytes(gzip.compress(trace.read_bytes()))
    assert bd.main([str(zipped), "--run-id", "synthetic", "--out", str(out)])["mean"] == result["mean"]
    assert (out / "synthetic.rank1_trace.json").exists()
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps([X("kernel", "cutlass_gemm", 0, 10)]))
    with pytest.raises(ValueError, match="no ProfilerStep"):
        bd.breakdown(empty)


def test_reject_incomplete_profiles_before_writing(trace, tmp_path):
    args = [str(trace), "--run-id", "trial", "--out", str(tmp_path / "out"), "--expected-steps"]
    with pytest.raises(ValueError, match="Expected 3 steps"):
        bd.main(args + ["3"])
    trace.write_text(json.dumps([X("user_annotation", "ProfilerStep#1", 0, 100)]))
    with pytest.raises(ValueError, match="Missing GPU"):
        bd.main(args + ["1"])
    assert not (tmp_path / "out").exists()


def test_gpu_launch_alignment(tmp_path):
    events = [
        X("user_annotation", "ProfilerStep#1", 0, 1000),
        X("user_annotation", "ProfilerStep#2", 1000, 1000),
        X("kernel", "stale", 0, 850, correlation=0),
        X("cuda_runtime", "cudaGraphLaunch", 50, 20, correlation=1),
        X("kernel", "nvjet_sm90_tst_256x128", 900, 600, correlation=1),
        X("kernel", "flash_bwd", 1500, 200, correlation=1),
        X("cuda_driver", "cuLaunchKernel", 1050, 20, correlation=2),
        X("kernel", "nvjet_sm90_qqtst_128x128", 1800, 500, correlation=2),
        X("user_annotation", "Optimizer.step#AdamW.step", 1700, 150),
        X("cuda_runtime", "cudaLaunchKernel", 1790, 20, correlation=3),
        X("kernel", "fused", 2300, 200, correlation=3),
    ]
    path = tmp_path / "launches.json"
    path.write_text(json.dumps(events))
    result = bd.breakdown(path, align_gpu=True)
    assert result["gpu_events_per_step"] == [2, 2]
    assert result["outside_events"] == 1
    assert result["other_kernels"] == []
    assert result["per_step"][0]["idle_ms"] == pytest.approx(.1)
    assert result["per_step"][1]["optimizer_ms"] == pytest.approx(.2)
    assert result["mean"]["matmul_ms"] == pytest.approx(.55)
    for corr, reason in [(4, "Unassigned"), (2, "overlap")]:
        path.write_text(json.dumps(events + [X("kernel", "test", 1200, 200, correlation=corr)]))
        with pytest.raises(ValueError, match=reason):
            bd.breakdown(path, align_gpu=True)


def test_review_separates_kernel_names_from_attribution(tmp_path):
    from analysis.review_traces import review
    trace = tmp_path / "s1-test" / "iteration_35" / "rank0_trace.json"
    trace.parent.mkdir(parents=True)
    events = []
    for i in range(3):
        t = i * 100
        events.extend([
            X("user_annotation", f"ProfilerStep#{i}", t, 100),
            X("cuda_runtime", "cudaGraphLaunch", t, 1, correlation=i),
            X("kernel", "float8_copy", t+2, 10, correlation=i),
            X("kernel", "triton_clamp_exp2", t+12, 20, correlation=i),
            X("kernel", "nvjet_sm90_tst_192", t+32, 50, correlation=i),
        ])
    trace.write_text(json.dumps(events))
    result, counts, ms = review(trace, tmp_path / "aligned")
    assert result["steps"] == 3 and counts["matmul"] == 3
    assert ms["float8"] == pytest.approx(.010)
    assert ms["clamp+exp2"] == pytest.approx(.020)
    assert review(trace, tmp_path / "aligned")[0] == result
