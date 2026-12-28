"""notes/FP8_HEAD.md is what the generator makes from the recorded rows and the kernel totals."""
from analysis import fp8_head


def test_head_report_matches_the_generator_and_the_rows():
    text = "\n".join(fp8_head.render()) + "\n"
    assert text == (fp8_head.ROOT / "notes/FP8_HEAD.md").read_text()
    recorded = fp8_head.rows()
    mid = {n: fp8_head.middle(fp8_head.timed(recorded, f"s8-{n}-flex-b4")) for n in fp8_head.RECIPES}
    # The finding: FP8 on the head alone is dear only while the head is left out of compilation.
    assert mid["fp8-head"] - mid["compile"] > 50 and mid["fp8-head-chead"] < mid["compile"] < mid["fp8-chead"]
    assert mid["fp8-blocks-eager"] > 2 * mid["fused"]
    billions = fp8_head.elements()
    assert round(billions["head"], 1) == 4.8 and round(billions["blocks"], 1) == 22.9
    assert text.count("| held |") == 7 and "**wrong**" not in text
