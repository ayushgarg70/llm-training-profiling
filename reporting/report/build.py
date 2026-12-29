"""Run python -m reporting.report.build at the project root."""
from pathlib import Path
import re

from .plots import data_tables, plots

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVISION = "49d33e4c5853c704339dd4ec9b6c80d66815bb00"
REPOSITORY = "https://github.com/ayushgarg70/llm-training-profiling"
# The ordered list also controls which content can enter the public page.
SECTIONS = [
    ("00_overview", "Report", "Overview"),
    ("01_method", "", "Measurement method"),
    ("02_single", "One GPU", "Step time and batch size"),
    ("03_fp8", "", "Rowwise FP8"),
    ("04_sharding", "One node", "Sharding and overlap"),
    ("05_overlap", "", "Cost of overlap"),
    ("06_context", "", "Sequence length"),
    ("07_network", "Multiple nodes", "Scaling and replication"),
    ("08_layouts", "", "8B layouts"),
    ("09_pipeline", "", "Pipeline parallelism"),
    ("10_validation", "", "Checking the 8B results"),
    ("11_evidence", "Reference", "Forecasts and scope"),
]


def build():
    checkout = ROOT
    def href(match):
        path = match[1]
        if path.startswith("#"):
            return match[0]
        if path == "REPOSITORY":
            return f'href="{REPOSITORY}/tree/{REVISION}"'
        if not re.fullmatch(r"[\w./-]+", path) or not (checkout / path).resolve().is_relative_to(checkout):
            raise ValueError(path)
        source = checkout / path
        if not source.exists():
            raise FileNotFoundError(source)
        kind = "tree" if source.is_dir() else "blob"
        return f'href="{REPOSITORY}/{kind}/{REVISION}/{path}"'

    figures = plots(checkout)
    tables = data_tables(checkout)
    sections, nav = [], []
    for i, (file, group, short) in enumerate(SECTIONS):
        html = (HERE / "content" / (file + ".html")).read_text().strip()
        if "{{forecast_summary}}" in html:
            html = html.replace("{{forecast_summary}}", (HERE / "content/forecast_summary.html").read_text().strip())
        title = re.search(r'<h[12] id="([a-z0-9]+)">', html)
        key = title[1]
        if group:
            nav.append(f'<li class="part">{group}</li>')
        nav.append(f'<li><a href="#{key}"><span>{i:02}</span>{short}</a></li>')
        if i:
            html = html.replace(title[0], title[0] + f'<span class="n">{i:02}</span>')
        html = html.replace("<table>", '<div class="tablewrap"><table>').replace("</table>", "</table></div>")
        html = re.sub(r'href="([^"]+)"', href, html)
        html = re.sub(r"\{\{fig:(\w+)\}\}", lambda m: figures.pop(m[1]), html)
        html = re.sub(r"\{\{table:(\w+)\}\}", lambda m: tables.pop(m[1]), html)
        html = html.replace('<div class="tablewrap">', '<div class="tablewrap" tabindex="0">')
        sections.append(f'<section aria-labelledby="{key}">\n{html}\n</section>\n')
    if figures or tables:
        raise ValueError(f"Unused figures {list(figures)} or tables {list(tables)}")
    base = (HERE.parent / "common/style.css").read_text().split("details.app")[0]
    css = base + (HERE / "report.css").read_text()
    js = (HERE / "report.js").read_text()
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Where does training time go? · Llama 3 on 1 to 32 H100s</title>
<meta name="description" content="A systems study of short Llama 3 training runs, from single-GPU FP8 conversion costs to communication overlap, network scaling and 8B parallel layouts.">
<style>{css}</style>
<script>try{{const value=localStorage.getItem('training-report-theme');if(['dark','light'].includes(value))document.documentElement.dataset.theme=value}}catch{{}}</script>
</head>
<body>
<a class="skip" href="#overview">Skip to report</a>
<div class="layout">
<nav class="toc" aria-label="Report contents">
<div class="brand"><span class="symbol" aria-hidden="true"><i></i><i></i><i></i></span>Training profiles
<button hidden id="contents" aria-expanded="false" aria-controls="links">Contents</button>
<button hidden id="theme" aria-label="Switch color theme"></button></div>
<ol id="links">{''.join(nav)}</ol>
</nav>
<main>{''.join(sections)}</main>
</div>
<div id="tip" aria-hidden="true"></div>
<script>{js}</script>
</body>
</html>
"""
    ids = re.findall(r' id="([^"]+)"', doc)
    missing = set(re.findall(r'href="#([^"]+)"', doc)) - set(ids)
    if missing or len(ids) != len(set(ids)):
        raise ValueError(f"Missing links {missing} or duplicate IDs")
    if re.search(r"/Users/|/private/|\bfile:|localhost|private/|{{(?:fig:|table:|forecast_summary)|/outputs/|<script src|/traces/|<!--", doc, re.I):
        raise ValueError("Unexpected local dependency or unfinished markup")
    out = ROOT / "docs/report/index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc)
    print(f"{out.name} · {len(sections)} sections · {doc.count('<figure ')} figures · {len(doc.encode()):,} bytes")


if __name__ == "__main__":
    build()
