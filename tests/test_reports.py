"""Checks for the offline reports and evidence lookup. Standard library only."""
import csv
import io
import json
import math
import re
import statistics
import unittest
from contextlib import redirect_stdout

from analysis import reader
from reporting.common.figures import tab

ROOT = reader.ROOT


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "data/runs.csv").open(newline="") as handle:
            cls.runs = {row["run_id"]: row for row in csv.DictReader(handle)}
        cls.pages = {key: (ROOT / f"docs/{key}/index.html").read_text() for key in reader.EDITIONS}

    def test_documents(self):
        landing = (ROOT / "docs/index.html").read_text()
        for key, page in self.pages.items():
            self.assertIn(f'href="{key}/index.html"', landing)
            self.assertEqual(len(re.findall(r'<h1\b', page)), 1)
            ids = re.findall(r'\sid="([^"]+)"', page)
            self.assertEqual(len(set(ids)), len(ids))
            self.assertFalse(set(re.findall(r'href="#([^"]+)"', page)) - set(ids))
            self.assertNotRegex(page, r"(?i){{|<script [^>]*src=|<link [^>]*stylesheet|<img |/Users/|file://|private/|\$\s*\d|preempt|approval")
            for path in re.findall(r'href="https://github\.com/ayushgarg70/llm-training-profiling/(?:blob|tree)/[0-9a-f]{40}/([^"]+)"', page):
                self.assertTrue((ROOT / path).exists(), path)

    def test_index_and_plot_tables(self):
        for key, (sections, charts) in {"lab": (23, 34), "report": (12, 20)}.items():
            self.assertEqual(len(dict(reader.entries(key))), sections)
            self.assertEqual(len(dict(reader.entries(key, True))), charts)
            figures = re.findall(r'<figure .*?</figure>', self.pages[key], re.S)
            self.assertEqual(len(figures), charts)
            for fig in figures:
                self.assertRegex(fig, r'<svg |<div class="bars">')
                self.assertIn("<table", fig)
                self.assertIn("data-tip=", fig)
        self.assertEqual(len(self.runs), 335)
        lab = self.pages["lab"]
        table = lab.split('<table class="runs">')[1].split("</table>", 1)[0]
        self.assertEqual(re.findall(r'<tr><td>(.*?)</td>', table), list(self.runs))
        self.assertLess(lab.index('id="t5"'), lab.index('id="t4b"'))
        self.assertLess(lab.index('id="t4b"'), lab.index('id="direct"'))
        for note in (ROOT / "notes").glob("*.md"):
            self.assertIn(f'notes/{note.name}</span>', lab)

    def test_steps(self):
        samples = json.loads((ROOT / "data/step_times.json").read_text())
        self.assertEqual(len(samples), 11)
        for key, steps in samples.items():
            self.assertEqual(len(steps), 60)
            self.assertEqual(len(steps), int(self.runs[key]["steps_timed"]))
            self.assertTrue(all(x > 0 and math.isfinite(x) for x in steps))
            # The chart samples rank 0. CSV times first take the median across ranks.
            self.assertAlmostEqual(statistics.median(steps), float(self.runs[key]["step_ms_median"]), delta=0.02)

    def test_transcribed_results(self):
        def rows(heading):
            return tab("EXPERIMENT_TABLES", heading)[1]

        def times(stem, date=None):
            values = [float(r["step_ms_median"]) for k, r in self.runs.items()
                      if k.startswith(stem + "-r") and (not date or r["date"] == date)]
            self.assertTrue(values, stem)
            return values

        for token, reference, unpinned, pinned, pair, pair_pinned in rows("CPU placement"):
            n = int(token.replace(",", ""))
            suffix = f"baseline-s{min(n, 1024)}-t{n}"
            ref = statistics.median(times("s2-always-g8-" + suffix))
            self.assertEqual(reference, f"{ref:.1f}")
            for cell, stems in [(unpinned, ["s3-node-n1g8"]), (pinned, ["s3-nodepin-n1g8", "s3p-node-n1g8"]),
                                (pair, ["s3-fsdp-n2g16"]), (pair_pinned, ["s3p-fsdp-n2g16"])]:
                prefixes = tuple(stem + "-c8-" + suffix + "-r" for stem in stems)
                values = [float(r["step_ms_median"]) for k, r in self.runs.items()
                          if k.startswith(prefixes) and r["date"] == "2026-12-24"]
                self.assertEqual(sorted(map(float, cell.split(", "))), sorted(round(x, 1) for x in values))

        for token, *cells in rows("Weak scaling"):
            n = token.replace(",", "")
            for cell, key in zip(cells[:3], ("node-n1g8", "pair-n2g16", "fsdp-n4g32"), strict=True):
                ms = statistics.mean(times(f"s4-{key}-c8-baseline-s1024-t{n}"))
                self.assertAlmostEqual(float(cell.split()[0]), ms, delta=0.051)

        for row, key in zip(rows("16 GPU layouts"), ("fsdp", "hsdp", "tp2", "tp4", "tp8"), strict=True):
            ms = statistics.mean(times(f"s5-{key}-n2g16-c8-8b-s4096-t4096"))
            self.assertAlmostEqual(float(row[1]), ms, delta=0.51)

        keys = ["compile-casts", "fp8-small", "fp8-nohead", "fp8-head", "fp8-filter", "fp8"]
        control = statistics.median(times("s7-compile-flex-b4"))
        for row, key in zip(rows("FP8 layer subsets"), keys, strict=True):
            ms = statistics.median(times(f"s7-{key}-flex-b4"))
            self.assertAlmostEqual(float(row[2]), ms, delta=0.051)
            self.assertAlmostEqual(float(row[3]), ms - control, delta=0.051)
        for label, ms, memory in rows("Head compilation"):
            key = label.split("`")[1] + "-flex-b4"
            self.assertEqual(float(ms), statistics.median(times(key)))
            peaks = [float(self.runs[f"{key}-r{i}"]["peak_mem_alloc_gb"]) for i in (1, 2, 3)]
            self.assertEqual(float(memory), statistics.median(peaks))

    def test_individual_controls(self):
        tables = ["Layout and pipeline timings", "Loss, capacity and sequence controls",
                  "Pinned two-node repeats", "Initial weights and final loss", "Same-cluster repeats"]
        total = 0
        for name in tables:
            headers, rows = tab("EXPERIMENT_TABLES", name)
            for key, value, *_ in rows:
                total += 1
                loss = headers[1] == "Final loss"
                raw = float(self.runs[key]["final_loss" if loss else "step_ms_median"])
                shown = float(value.split()[0].replace(",", ""))
                self.assertAlmostEqual(raw, shown, delta=0.0000051 if loss else 0.051)
        self.assertEqual(total, 57)

    def test_reader(self):
        def lookup(*args):
            out = io.StringIO()
            with redirect_stdout(out):
                reader.main(args)
            return out.getvalue()

        run = "s8-fp8-head-chead-flex-b4-r1"
        self.assertEqual(json.loads(lookup("--run", run).split("\n", 1)[1]), self.runs[run])
        self.assertIn("MFU = (Q F) / (n P t_step)", lookup("--section", "lab:model"))
        self.assertIn("60.8", lookup("--section", "report:fp8"))
        self.assertIn("-7.6", lookup("--figure", "lab:fp8headsteps"))
        self.assertIn("docs/lab/index.html#t9", lookup("--search", "60.8"))
        self.assertNotIn("data-tip", lookup("--section", "lab:t4a"))
        self.assertEqual(len(lookup("--list").splitlines()), 89)


if __name__ == "__main__":
    unittest.main()
