"""The cross-rank split of NCCL kernel time into transfer and waiting."""
import pytest

from analysis.node_comm import op_of, summarize


def doc(rank0, rank1, window=(0, 10_000)):
    return {"run_id": "s2-test", "ranks": [
        {"rank": 0, "windows": [list(window)], "steps": [rank0]},
        {"rank": 1, "windows": [list(window)], "steps": [rank1]}]}


def test_early_rank_waits_and_the_floor_is_the_late_rank():
    # Rank 0 reaches the gather 3 ms before rank 1. Both finish together after a 1 ms transfer.
    # The scatter starts together; rank 1 overlaps half of it with compute.
    s = summarize(doc(
        [["AllGather", 1000, 5000, 0], ["ReduceScatter", 6000, 8000, 0]],
        [["AllGather", 4000, 5000, 0], ["ReduceScatter", 6000, 8000, 1000]]))
    assert s["collectives"] == 2
    assert s["floor_gather_ms"] == pytest.approx(1.0)
    assert s["floor_scatter_ms"] == pytest.approx(2.0)
    assert s["floor_ms"] == pytest.approx(3.0)
    assert s["kernel_max_ms"] == pytest.approx(6.0)       # rank 0: 4 ms gather with waiting + 2 ms scatter
    assert s["kernel_median_ms"] == pytest.approx(4.5)
    assert s["exposed_floor_ms"] == pytest.approx(2.0)    # 1 ms gather on rank 1 + 1 ms scatter on rank 1
    assert s["exposed_first_gather_ms"] == pytest.approx(1.0)
    assert s["exposed_last_scatter_ms"] == pytest.approx(1.0)
    assert s["exposed_max_ms"] == pytest.approx(6.0)
    assert s["exposed_min_ms"] == pytest.approx(2.0)
    assert s["step_ms"] == pytest.approx(10.0)
    assert s["end_spread_us"] == 0


def test_ranks_must_agree_on_the_order():
    with pytest.raises(ValueError, match="disagree"):
        summarize(doc([["AllGather", 0, 1, 0]], [["ReduceScatter", 0, 1, 0]]))


def test_kernel_names():
    assert op_of("ncclDevKernel_ReduceScatter_Sum_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>*)") == "ReduceScatter"
    assert op_of("ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>*)") == "AllGather"
    with pytest.raises(ValueError):
        op_of("ncclDevKernel_Broadcast_RING_LL")
