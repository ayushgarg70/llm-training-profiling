from analysis.pilot_report import ladder_comparison


def test_ladder_stops_at_unverified_change():
    common = dict(micro_batch="4", seq_len="4096", grad_accum="1", peak_mem_alloc_gb="42")
    base, fused = "t1-base-flex-b4", "t2-fused-flex-b4"
    groups = {name: [dict(common, tokens_per_s_per_gpu=speed, step_ms_median=ms)] * 3
              for name, speed, ms in [(base, "100", "11"), (fused, "110", "10")]}
    loss = [dict(common, run_id=base + "-loss", final_loss="6"),
            dict(common, run_id=fused + "-loss", final_loss="6.03", parity_ok="True", parity_baseline=base + "-loss")]
    rows = list(ladder_comparison(groups, loss))
    assert rows[-1][2:] == ["+10.0%", "+10.0%", "-1.00", "42.00", "+0.50%"]
    for change in ({"parity_ok": "False"}, {"final_loss": "6.1"}, {"micro_batch": "5"}, {"parity_baseline": "wrong"}):
        assert len(list(ladder_comparison(groups, [loss[0], loss[1] | change]))) == 1
    groups[fused].pop()
    assert len(list(ladder_comparison(groups, loss))) == 1


def test_control_forecast_held_out_runs():
    from analysis.control_forecast import comparison
    runs = []
    for t, ms in [(1024, 100), (2048, 102), (4096, 120)]:
        for i in (1, 2, 3):
            runs.append(dict(run_id=f"s1-control-baseline-flex-s1024-t{t}-r{i}", step_ms_median=ms,
                             steps_timed=60, final_loss=""))
    runs.extend(dict(run_id=f"t1-base-flex-b4-r{i}", mfu_bf16=.415, steps_timed=60, final_loss="")
                for i in (1, 2, 3))
    assert list(comparison(runs)) == [["4,096", "1,024", "120.00", "107.92", "-12.08", "101.00", "-19.00"]]
    runs[7]["steps_timed"] = 20
    assert list(comparison(runs)) == []
