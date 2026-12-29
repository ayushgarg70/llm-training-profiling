"""Generate the standalone chronological edition from the companion checkout."""
from pathlib import Path
import re

import markdown

from reporting.common import figures
from reporting.report.build import REPOSITORY, REVISION

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = ("00_register", "02_method", "03_one_gpu", "04_one_node", "05_two_nodes",
         "07_big_model", "06_four_nodes", "08_after", "08b_fp8", "09_wrap")
NAV = [
    ("start", "Lab report", "Overview"), ("register", "", "Experiment log"),
    ("setup", "Dec 20 · Setup", "Workload and timing"), ("model", "", "Initial estimates"),
    ("t0", "Dec 22–24 · 1B", "T0 · Calibration"), ("t1", "", "T1 · BF16 baseline"),
    ("t2", "", "T2 · Optimizations"), ("t3", "", "T3 · Eight GPUs"),
    ("t4a", "", "T4 · Two nodes"),
    ("t5", "Dec 25 · Layouts", "T5 · 8B layouts"), ("t7", "", "T7 · Pipelines"),
    ("t6", "", "T6 · Sequence length"), ("loss", "", "Loss controls"),
    ("t4b", "Dec 25 · Scaling", "T4 · Four nodes"), ("after", "", "Trace analysis"),
    ("direct", "", "T8 · Concurrent work"),
    ("fp8a", "Dec 28 · FP8", "Conversion estimates"),
    ("t9", "", "T9 · Layer subsets"), ("t10", "", "T10 · Compiled head"),
    ("scorecard", "Reference", "Forecasts vs results"), ("wrong", "", "Error analysis"),
    ("open", "", "Limits and open tests"), ("appendix", "", "Runs and source tables"),
]
NOTES = {
    "EXPERIMENT_TABLES": "Setup, estimates and intermediate comparisons",
    "PREDICTIONS": "Dated forecasts, rejection criteria and scorecards",
    "RESULTS": "One GPU · measurements", "TRACES": "One GPU · kernel times",
    "NODE": "Eight GPUs · measurements", "NODE_COMM": "Eight GPUs · per-collective times",
    "CLUSTER": "Two nodes · bandwidth and CPU affinity",
    "LAYOUTS": "8B layouts, pipelines and sequence length", "WIDE": "Four nodes · scaling",
    "QUESTIONS": "Matched calls, rank delays and attention",
    "CONTENTION": "T8 · concurrent work", "FP8": "FP8 · conversion arithmetic",
    "FP8_CONTROLS": "T9 · layer controls", "FP8_HEAD": "T10 · compiler boundaries",
}


def anchor(name):
    return "app-" + name.lower().replace("_", "-")


def note_text(name):
    """Keep numerical records and omit operational and editorial context from the page."""
    source = (ROOT / "notes" / f"{name}.md").read_text()
    if name == "PREDICTIONS":
        source = re.sub(r"Written at 09:19 UTC with Stage 2 .*?\. No run", "Written at 09:19 UTC. No run", source)
        source = re.sub(r", including across the VM restart", "", source)
        source = source.replace("second, on-demand node", "second node")
        source = source.replace("before any cluster exists", "before any two-node runs")
        source = source.replace("before any four-node cluster exists", "before any four-node runs")
        source = re.sub(r"283 to 328 GB/s in .*\nall-reduce tutorial", "283 to 328 GB/s reference range", source)
        source = re.sub(r"One two-node .*?12 of the 14\nsweeps .*?Numbers are from `data/ib/`\.",
                        "The initial two-node test covered 12 of 14 sweeps before training (`data/ib_proving/`).", source)
        source = re.sub(r"not measured \(preemption\)", "unmeasured", source)
        source = re.sub(r"runs the training \(.*\n.*?, two eight-H100", "runs the training (two eight-H100", source)
        source = re.sub(r"measured on a \w+ node: this", "measured on a different node. This", source)
        source = re.sub(r"data/ib_proving, a .*? cluster", "data/ib_proving", source)
        source = re.sub(r"data/nvlink, a \w+\nnode", "data/nvlink", source)
        source = source.replace(" (found today on a laptop)", "").replace("rented H100s", "H100s")
        source = re.sub(r"How the result will be read.*?Prediction 3 decides",
                        "[…] Prediction 3 decides", source, flags=re.S)
        source = source.replace(", and the first article's conclusion is wrong", "")
    return (source.replace("another provider's machines", "different nodes")
            .replace("another provider's machine", "a different node")
            .replace("one Together node", "one eight-GPU node")
            .replace("REPORT.md: below", "below")
            .replace("hidden communication is paid for by the compute on the same",
                     "hidden communication increases compute time on the same"))


def reference(match):
    path = match[1].split("#")[0]
    name = Path(path).stem
    if path.endswith(".md") and name in NOTES:
        return f'href="#{anchor(name)}"'
    src = (ROOT / "notes" / path).resolve()
    if not src.exists():
        raise FileNotFoundError(src)
    kind = "tree" if src.is_dir() else "blob"
    return f'href="{REPOSITORY}/{kind}/{REVISION}/{src.relative_to(ROOT)}"'


def appendix():
    items = ['<h2 id="appendix">Run index and source tables</h2>',
             f'<p>Expand an entry to inspect the measurements offline. The <a href="{REPOSITORY}">companion repository</a> '
             'includes the data, code, full forecast log and a reader guide. These excerpts are abridged. '
             'The dated log retains its original first-person observations and historical forecasts. '
             'Operational details are omitted and hardware labels are shortened. The run index displays rounded values.</p>',
             '<details class="app" id="app-runs"><summary>All recorded runs <span>data/runs.csv</span></summary>',
             figures.runs_table(), '</details>']
    for name, label in NOTES.items():
        text = markdown.markdown(note_text(name), extensions=["tables", "sane_lists", "fenced_code"])
        text = re.sub(r'href="([^"]+)"', reference, text)
        text = re.sub(r'<(/?)h([1-6])>', lambda m: f'<{m[1]}h{min(6, int(m[2])+2)}>', text)
        text = text.replace("<table>", '<div class="tablewrap"><table>').replace("</table>", "</table></div>")
        items.append(f'<details class="app" id="{anchor(name)}"><summary>{label} '
                     f'<span>notes/{name}.md</span></summary><div class="md">{text}</div></details>')
    return "\n".join(items)


def table(match):
    head, rows = figures.tab(match[1], match[2], int(match[3]))

    def row(tag, cells):
        if len(cells) != len(head):
            raise ValueError(f"Ragged row in {match[0]}: {cells}")
        # A lone '#' is a column label, not a Markdown heading.
        formatted = [markdown.markdown(v).removeprefix("<p>").removesuffix("</p>")
                     if v != "#" else "No." for v in cells]
        return "<tr>" + "".join(f"<{tag}>{v}</{tag}>" for v in formatted) + "</tr>"

    content = row("th", head) + "</thead><tbody>" + "".join(row("td", values) for values in rows)
    return f'<div class="tablewrap"><table><thead>{content}</tbody></table></div>'


def build():
    sections = [(HERE / "content" / f"{file}.html").read_text().strip() for file in FILES]
    html = "\n".join(sections + [appendix()])
    html = re.sub(r"<!--part:.*?-->\n?", "", html)
    html = re.sub(r"\{\{tab:(\w+)\|([^|]+)\|(\d+)\}\}", table, html)
    html = re.sub(r"\{\{fig:(\w+)\}\}", lambda m: figures.FIGURES[m[1]](), html)
    html = html.replace('<div class="tablewrap"', '<div class="tablewrap" tabindex="0"')
    html = re.sub(r'(<svg .*?</svg>)', r'<div class="plot" tabindex="0">\1</div>', html, flags=re.S)
    headings = re.findall(r'<h[12] id="([^"]+)">', html)
    if headings != [item[0] for item in NAV]:
        raise ValueError(headings)
    nav = []
    for i, (key, group, label) in enumerate(NAV):
        if group:
            nav.append(f'<li class="part">{group}</li>')
        nav.append(f'<li><a href="#{key}"><span>{i:02}</span>{label}</a></li>')
        if i:
            heading = f'<h2 id="{key}">'
            html = html.replace(heading, heading + f'<span class="n">{i:02}</span>')
    css = "\n".join((HERE.parent / path).read_text() for path in ["common/style.css", "report/report.css", "lab/lab.css"])
    js = (HERE.parent / "report/report.js").read_text() + "\n" + (HERE / "lab.js").read_text()
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Training Llama 3 on 1–32 H100s · Chronological lab report</title>
<meta name="description" content="Experiment-by-experiment training forecasts, controls, measurements and source tables from 335 runs on H100 GPUs.">
<style>{css}</style>
<script>try{{const value=localStorage.getItem('training-report-theme');if(['dark','light'].includes(value))document.documentElement.dataset.theme=value}}catch{{}}</script>
</head>
<body>
<a class="skip" href="#start">Skip to report</a>
<div class="layout">
<nav class="toc" aria-label="Lab report contents">
<div class="brand"><span class="symbol" aria-hidden="true"><i></i><i></i><i></i></span>Training lab
<button hidden id="contents" aria-expanded="false" aria-controls="links">Contents</button>
<button hidden id="theme" aria-label="Switch color theme"></button></div>
<ol id="links">{''.join(nav)}</ol>
</nav>
<main>{html}</main>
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
    if re.search(r"{{|<!--|/Users/|private/|file://|<script src|<img |\$\s*\d|\bpreempt|\bapproval"
                 r"|\bprovider|\brented\b|on-demand|\blaptop\b|\bVM\b|Together node|first article", doc, re.I):
        raise ValueError("Unresolved markup, external asset or operational detail")
    out = ROOT / "docs/lab/index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(line.rstrip() for line in doc.splitlines()) + "\n")
    print(f"{out.name} · {len(headings)} sections · {doc.count('<figure ')} figures · "
          f"{doc.count('<table')} tables · {out.stat().st_size:,} bytes")


if __name__ == "__main__":
    build()
