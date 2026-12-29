"""Inline-SVG chart primitives for the study report. No dependencies, no network.

Every chart is a <figure> with a title, a legend when there are two or more series, the SVG (marks carry `data-tip`
for the hover layer in app.js) and a collapsed table of the same numbers. Colours are CSS classes (c1..c8, mute,
neg, pos), so light and dark themes are chosen in style.css, not here.
"""
from __future__ import annotations

import html
import math

W = 760
INK = "ink"
esc = html.escape


def num(v, digits=1):
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if digits == 0:
        return f"{v:,.0f}"
    return f"{v:,.{digits}f}"


def ticks(lo, hi, target=5):
    """Round tick values covering lo..hi."""
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / target
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step) * step
    out, v = [], start
    while v < hi + step * 0.999:
        out.append(round(v, 10))
        v += step
    return out


def tick_label(v):
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:g}"


def tip(*lines):
    return esc("\n".join(str(x) for x in lines if x is not None), quote=True)


def text(x, y, s, cls="tick", anchor="middle", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}"{extra}>{esc(str(s))}</text>'


def wrap(label, width_chars):
    """Split a label into at most two lines."""
    label = str(label)
    if len(label) <= width_chars or " " not in label:
        return [label]
    words, best = label.split(" "), None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        score = max(len(a), len(b))
        if best is None or score < best[0]:
            best = (score, a, b)
    return [best[1], best[2]]


def table_html(headers, rows, cls="data"):
    head = "".join(f"<th>{esc(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(num(c) if not isinstance(c, str) else c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tablewrap"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def legend_html(series, classes, dashed=()):
    items = []
    for name, cls in zip(series, classes):
        kind = " dash" if name in dashed else ""
        items.append(f'<span class="key"><i class="sw {cls}{kind}"></i>{esc(name)}</span>')
    return '<div class="legend">' + "".join(items) + "</div>"


def figure(fid, title, sub, svg, legend="", table=None, note=""):
    tv = ""
    if table:
        tv = f'<details class="tv"><summary>Numbers behind this chart</summary>{table_html(*table)}</details>'
    note = f'<p class="fignote">{note}</p>' if note else ""
    return (f'<figure class="chart" id="fig-{fid}"><figcaption><strong>{esc(title)}</strong><span>{sub}</span></figcaption>'
            f"{legend}{svg}{note}{tv}</figure>")


def svg_open(h, label):
    return f'<svg viewBox="0 0 {W} {h}" role="img" aria-label="{esc(label, quote=True)}" style="max-width:{W}px">'


def y_axis(lo, hi, top, bottom, left, right, unit=""):
    tv = ticks(lo, hi)
    lo, hi = tv[0], tv[-1]
    scale = lambda v: bottom - (v - lo) / (hi - lo) * (bottom - top)
    parts = []
    for t in tv:
        y = scale(t)
        parts.append(f'<line x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        parts.append(text(left - 8, y + 4, tick_label(t), anchor="end"))
    if unit:
        parts.append(text(left - 8, top - 10, unit, anchor="end"))
    parts.append(f'<line x1="{left}" x2="{right}" y1="{scale(max(lo, 0)):.1f}" y2="{scale(max(lo, 0)):.1f}" class="axis"/>')
    return scale, "".join(parts)


def ref_lines(refs, scale, left, right, outside=False):
    out = []
    for value, label in refs or ():
        y = scale(value)
        out.append(f'<line x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}" class="ref"/>')
        if outside:
            for j, line in enumerate(wrap(label, 14)):
                out.append(text(right + 6, y + 4 + j * 16, line, cls="reflabel", anchor="start"))
        else:
            out.append(text(left + 6, y - 5, label, cls="reflabel", anchor="start"))
    return "".join(out)


def rounded_top(x, y, w, h, r=4):
    r = max(0.0, min(r, w / 2, h))
    return (f'<path d="M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + w - r:.1f} '
            f'Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z"')


def rounded_right(x, y, w, h, r=4):
    if w < 0:
        x, w = x + w, -w
        r = max(0.0, min(r, w, h / 2))
        return (f'<path d="M{x + w:.1f},{y:.1f} H{x + r:.1f} Q{x:.1f},{y:.1f} {x:.1f},{y + r:.1f} V{y + h - r:.1f} '
                f'Q{x:.1f},{y + h:.1f} {x + r:.1f},{y + h:.1f} H{x + w:.1f} Z"')
    r = max(0.0, min(r, w, h / 2))
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h - r:.1f} '
            f'Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z"')


def vbars(fid, title, sub, groups, series, values, unit="ms", digits=1, refs=None, labels=None, ymax=None, note="",
          classes=None, height=300, xlabel=""):
    """Grouped vertical bars. values[s][g]; None leaves a gap."""
    classes = classes or [f"c{i + 1}" for i in range(len(series))]
    left, right, top, bottom = 56, W - (96 if refs else 16), 26, height - (52 if xlabel else 38)
    flat = [v for row in values for v in row if v is not None] + [r[0] for r in refs or ()]
    scale, axis = y_axis(0, ymax or max(flat) * 1.08, top, bottom, left, right, unit)
    band = (right - left) / len(groups)
    k = len(series)
    bw = min(24.0, (band * 0.72 - 2 * (k - 1)) / k)
    if labels is None:
        labels = len(groups) * k <= 12
    gap = 2.0
    if labels and k > 1:  # value labels need room: spread the bars of a group, or drop the labels if the band is too narrow
        widest = max(len(num(v, digits)) for v in flat) * 6.3
        gap = max(2.0, widest - bw + 5)
        if bw * k + gap * (k - 1) > band * 0.92:
            labels, gap = False, 2.0
    total = bw * k + gap * (k - 1)
    parts = [svg_open(height, title), axis]
    for g, group in enumerate(groups):
        x0 = left + band * g + (band - total) / 2
        for s, name in enumerate(series):
            v = values[s][g]
            if v is None:
                continue
            x, y = x0 + s * (bw + gap), scale(v)
            shown = f"{num(v, digits)} {unit}".strip()
            parts.append(f'<g class="mark">{rounded_top(x, y, bw, scale(0) - y)} class="{classes[s]}"/>')
            if labels:
                parts.append(text(x + bw / 2, y - 5, num(v, digits), cls="val"))
            head = f"{group}" if k == 1 else f"{group} · {name}"
            parts.append(f'<rect x="{x - 1:.1f}" y="{top}" width="{bw + 2:.1f}" height="{bottom - top}" class="hit" data-tip="{tip(head, shown)}"/></g>')
        for i, line in enumerate(wrap(group, max(8, int(band / 6.3)))):
            parts.append(text(left + band * g + band / 2, bottom + 16 + i * 13, line))
    if xlabel:
        parts.append(text((left + right) / 2, height - 6, xlabel, cls="axislabel"))
    parts.append(ref_lines(refs, scale, left, right, outside=True))
    parts.append("</svg>")
    table = (["", *series], [[group, *[num(values[s][g], digits) for s in range(k)]] for g, group in enumerate(groups)])
    legend = legend_html(series, classes) if k > 1 else ""
    return figure(fid, title, sub, "".join(parts), legend, table, note)


def lines(fid, title, sub, xs, series, values, unit="ms", digits=1, refs=None, xlabel="", dashed=(), numeric=False,
          xmarks=None, note="", classes=None, height=330, ymin=0, xfmt=None, endlabels=True):
    """Lines over a shared x. xs are labels (evenly spaced) or numbers when numeric. values[s][i]; None breaks the line."""
    classes = classes or [f"c{i + 1}" for i in range(len(series))]
    left, right, top, bottom = 56, W - (150 if endlabels else 20), 26, height - 50
    flat = [v for row in values for v in row if v is not None] + [r[0] for r in refs or ()]
    scale, axis = y_axis(ymin if ymin is not None else min(flat), max(flat) * 1.05, top, bottom, left, right, unit)
    xfmt = xfmt or (lambda v: f"{v:,}" if isinstance(v, (int, float)) else str(v))
    if numeric:
        lo, hi = 0, max(xs)
        xpos = [left + 14 + (x - lo) / (hi - lo) * (right - left - 28) for x in xs]
    else:
        step = (right - left) / len(xs)
        xpos = [left + step * (i + 0.5) for i in range(len(xs))]
    parts = [svg_open(height, title), axis]
    shown_at = -1e9
    for i, x in enumerate(xs):
        if xpos[i] - shown_at >= 44:  # skip a tick label that would run into the one before it
            parts.append(text(xpos[i], bottom + 16, xfmt(x)))
            shown_at = xpos[i]
    if xlabel:
        parts.append(text((left + right) / 2, height - 8, xlabel, cls="axislabel"))
    for value, label in xmarks or ():
        if numeric:
            xm = left + 14 + (value - 0) / (max(xs) - 0) * (right - left - 28)
        else:  # a position between categories, given as a fractional index
            xm = left + (right - left) / len(xs) * (value + 0.5)
        parts.append(f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="{top}" y2="{bottom}" class="ref"/>')
        parts.append(text(xm + 5, top + 10, label, cls="reflabel", anchor="start"))
    parts.append(ref_lines(refs, scale, left, right))
    ends = []
    for s, name in enumerate(series):
        pts, d = [(xpos[i], scale(v)) for i, v in enumerate(values[s]) if v is not None], ""
        run = False
        for i, v in enumerate(values[s]):
            if v is None:
                run = False
                continue
            d += f'{"L" if run else "M"}{xpos[i]:.1f},{scale(v):.1f} '
            run = True
        dash = " dash" if name in dashed else ""
        parts.append(f'<path d="{d}" class="line l{classes[s][1:] if classes[s].startswith("c") else classes[s]}{dash}"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="dot {classes[s]}"/>')
        if pts:
            ends.append([pts[-1][1], pts[-1][0], name])
    if endlabels:
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 16 * len(wrap(ends[i - 1][2], 22)) + 3)
        for y, x, name in ends:
            for j, line in enumerate(wrap(name, 22)):
                parts.append(text(x + 10, y + 4 + j * 16, line, cls="endlabel", anchor="start"))
    edges = [left] + [(xpos[i] + xpos[i + 1]) / 2 for i in range(len(xs) - 1)] + [right]
    for i, x in enumerate(xs):
        rows = [f"{name}: {num(values[s][i], digits)} {unit}".strip() for s, name in enumerate(series) if values[s][i] is not None]
        head = f"{xlabel}: {xfmt(x)}" if xlabel else xfmt(x)
        parts.append(f'<g class="col"><line x1="{xpos[i]:.1f}" x2="{xpos[i]:.1f}" y1="{top}" y2="{bottom}" class="xhair"/>'
                     f'<rect x="{edges[i]:.1f}" y="{top}" width="{edges[i + 1] - edges[i]:.1f}" height="{bottom - top}" class="hit" '
                     f'data-tip="{tip(head, *rows)}"/></g>')
    parts.append("</svg>")
    table = ([xlabel or "", *series], [[xfmt(x), *[num(values[s][i], digits) for s in range(len(series))]] for i, x in enumerate(xs)])
    legend = legend_html(series, classes, dashed) if len(series) > 1 else ""
    return figure(fid, title, sub, "".join(parts), legend, table, note)


def hstack(fid, title, sub, rows, series, values, unit="ms", digits=1, note="", classes=None, labelw=200, totals=True, marks=None):
    """Horizontal stacked bars. values[r][s]. marks: optional {row index: (value, label)} drawn as a tick on that row."""
    classes = classes or [f"c{i + 1}" for i in range(len(series))]
    rh, top = 32, 10
    height = top + rh * len(rows) + 34
    left, right = labelw, W - 70
    sums = [sum(v for v in row if v is not None) for row in values]
    extra = [m[0] for m in (marks or {}).values()]
    tv = ticks(0, max(sums + extra) * 1.02)
    hi = tv[-1]
    xs = lambda v: left + v / hi * (right - left)
    bottom = top + rh * len(rows)
    parts = [svg_open(height, title)]
    for t in tv:
        parts.append(f'<line x1="{xs(t):.1f}" x2="{xs(t):.1f}" y1="{top}" y2="{bottom}" class="grid"/>')
        parts.append(text(xs(t), bottom + 16, tick_label(t)))
    parts.append(text(right, bottom + 30, unit, anchor="end"))
    for r, row in enumerate(rows):
        y = top + rh * r + 7
        for j, line in enumerate(wrap(row, int(labelw / 6.4))):
            parts.append(text(left - 10, y + (13 if len(wrap(row, int(labelw / 6.4))) == 1 else 7) + j * 12, line, cls="rowlabel", anchor="end"))
        x = 0.0
        last = max((s for s, v in enumerate(values[r]) if v), default=0)
        for s, name in enumerate(series):
            v = values[r][s]
            if not v:
                continue
            x0, x1 = xs(x), xs(x + v)
            w = max(0.5, x1 - x0 - 2)
            share = f"{v / sums[r]:.0%} of {num(sums[r], digits)}" if sums[r] else ""
            shape = rounded_right(x0, y, w, 18) if s == last else f'<rect x="{x0:.1f}" y="{y:.1f}" width="{w:.1f}" height="18"'
            parts.append(f'<g class="mark">{shape} class="{classes[s]}"/>'
                         f'<rect x="{x0:.1f}" y="{y - 6:.1f}" width="{max(w, 3):.1f}" height="30" class="hit" '
                         f'data-tip="{tip(row, f"{name}: {num(v, digits)} {unit}", share)}"/></g>')
            x += v
        if totals:
            edge = max(sums[r], marks[r][0]) if marks and r in marks else sums[r]
            parts.append(text(xs(edge) + 7, y + 13, num(sums[r], digits), cls="val", anchor="start"))
        if marks and r in marks:
            mv, ml = marks[r]
            parts.append(f'<line x1="{xs(mv):.1f}" x2="{xs(mv):.1f}" y1="{y - 5:.1f}" y2="{y + 23:.1f}" class="ref"/>')
            parts.append(f'<rect x="{xs(mv) - 12:.1f}" y="{y - 6:.1f}" width="24" height="30" class="hit" data-tip="{tip(row, f"{ml}: {num(mv, digits)} {unit}")}"/>')
    parts.append(f'<line x1="{left}" x2="{left}" y1="{top}" y2="{bottom}" class="axis"/></svg>')
    table = (["", *series, "Total"], [[row, *[num(v, digits) for v in values[r]], num(sums[r], digits)] for r, row in enumerate(rows)])
    return figure(fid, title, sub, "".join(parts), legend_html(series, classes), table, note)


def hbars(fid, title, sub, rows, unit="%", digits=1, diverging=False, note="", labelw=280, signed=None, ref=None):
    """One horizontal bar per row. rows: (label, value) or (heading, None) for a group heading.
    diverging colours by sign around a zero line. ref: (value, label) vertical reference line."""
    signed = diverging if signed is None else signed
    rh, top = 26, (24 if ref else 8)
    height = top + rh * len(rows) + 30
    left, right = labelw, W - 70
    vals = [v for _, v in rows if v is not None] + ([ref[0]] if ref else [])
    lo, hi = (min(0, min(vals)), max(0, max(vals)))
    tv = ticks(lo, hi)
    lo, hi = tv[0], tv[-1]
    xs = lambda v: left + (v - lo) / (hi - lo) * (right - left)
    bottom = top + rh * len(rows)
    parts = [svg_open(height, title)]
    for t in tv:
        parts.append(f'<line x1="{xs(t):.1f}" x2="{xs(t):.1f}" y1="{top}" y2="{bottom}" class="grid"/>')
        parts.append(text(xs(t), bottom + 16, tick_label(t) + (unit if unit == "%" else "")))
    if unit != "%":
        parts.append(text(right + 24, bottom + 16, unit, anchor="start"))
    for r, (label, v) in enumerate(rows):
        y = top + rh * r + 5
        if v is None:
            parts.append(text(8, y + 13, label, cls="grouphead", anchor="start"))
            continue
        parts.append(text(left - 10, y + 12, label, cls="rowlabel", anchor="end"))
        w = xs(v) - xs(0)
        cls = ("pos" if v > 0 else "neg") if diverging else "c1"
        shown = f"{v:+,.{digits}f}" if signed else num(v, digits)
        shown += unit if unit == "%" else f" {unit}"
        parts.append(f'<g class="mark">{rounded_right(xs(0), y, w, 16)} class="{cls}"/>'
                     f'<rect x="{left}" y="{y - 5:.1f}" width="{right - left}" height="26" class="hit" data-tip="{tip(label, shown)}"/></g>')
        end = xs(v) + (6 if v >= 0 else -6)
        parts.append(text(end, y + 12, shown, cls="val", anchor="start" if v >= 0 else "end"))
    parts.append(f'<line x1="{xs(0):.1f}" x2="{xs(0):.1f}" y1="{top}" y2="{bottom}" class="axis"/>')
    if ref:
        parts.append(f'<line x1="{xs(ref[0]):.1f}" x2="{xs(ref[0]):.1f}" y1="{top}" y2="{bottom}" class="ref"/>')
        parts.append(text(xs(ref[0]), top - 8, ref[1], cls="reflabel"))
    parts.append("</svg>")
    table = (["", unit], [[label, "" if v is None else (f"{v:+,.{digits}f}" if signed else num(v, digits))] for label, v in rows])
    return figure(fid, title, sub, "".join(parts), "", table, note)


def strip(fid, title, sub, rows, values, unit="ms", refs=None, note="", labelw=250, summary=None, xmax=None):
    """One row of dots per run. values[r] is a list of numbers. refs: vertical lines (value, label).
    Points above xmax are not drawn (the caller says how many in the note); the table still covers all of them."""
    rh, top = 30, 22
    height = top + rh * len(rows) + 34
    left, right = labelw, W - 20
    flat = [v for row in values for v in row if xmax is None or v <= xmax]
    tv = ticks(min(flat), max(flat))
    lo, hi = tv[0], tv[-1]
    xs = lambda v: left + (v - lo) / (hi - lo) * (right - left)
    bottom = top + rh * len(rows)
    parts = [svg_open(height, title)]
    for t in tv:
        parts.append(f'<line x1="{xs(t):.1f}" x2="{xs(t):.1f}" y1="{top}" y2="{bottom}" class="grid"/>')
        parts.append(text(xs(t), bottom + 16, tick_label(t)))
    parts.append(text(right, bottom + 30, unit, anchor="end"))
    for value, label in refs or ():
        parts.append(f'<line x1="{xs(value):.1f}" x2="{xs(value):.1f}" y1="{top - 6}" y2="{bottom}" class="ref"/>')
        parts.append(text(xs(value) + 5, top - 8, label, cls="reflabel", anchor="start"))
    for r, row in enumerate(rows):
        y = top + rh * r + rh / 2
        parts.append(text(left - 10, y + 4, row, cls="rowlabel", anchor="end"))
        for i, v in enumerate(values[r]):
            if xmax is not None and v > xmax:
                continue
            jitter = ((i * 7919) % 11 - 5) * 0.9
            parts.append(f'<circle cx="{xs(v):.1f}" cy="{y + jitter:.1f}" r="3.5" class="pt c1"/>')
        info = summary[r] if summary else f"{len(values[r])} steps"
        parts.append(f'<rect x="{left}" y="{y - rh / 2:.1f}" width="{right - left}" height="{rh}" class="hit" data-tip="{tip(row, *info)}"/>')
    parts.append("</svg>")
    table = (["Run", "Steps", "Lowest", "Median", "Highest"],
             [[row, str(len(v)), num(min(v)), num(sorted(v)[len(v) // 2]), num(max(v))] for row, v in zip(rows, values)])
    return figure(fid, title, sub, "".join(parts), "", table, note)


def timeline(fid, title, sub, rows, spans, kinds, unit="ms", note="", labelw=150, annotations=None, table=None):
    """Intervals on a time axis. spans[r] = list of (start, end, kind index, tip lines). annotations[r] = [(x, label)]."""
    rh, top = 46, 30
    height = top + rh * len(rows) + 34
    left, right = labelw, W - 20
    hi = ticks(0, max(e for row in spans for _, e, _, _ in row))[-1]
    xs = lambda v: left + v / hi * (right - left)
    bottom = top + rh * len(rows)
    parts = [svg_open(height, title)]
    for t in ticks(0, hi):
        parts.append(f'<line x1="{xs(t):.1f}" x2="{xs(t):.1f}" y1="{top - 8}" y2="{bottom}" class="grid"/>')
        parts.append(text(xs(t), bottom + 16, tick_label(t)))
    parts.append(text(right, bottom + 30, unit + " from the start of the step", anchor="end"))
    for r, row in enumerate(rows):
        y = top + rh * r + 14
        for j, line in enumerate(wrap(row, int(labelw / 6.4))):
            parts.append(text(left - 10, y + 8 + j * 12, line, cls="rowlabel", anchor="end"))
        for start, end, kind, lines_ in spans[r]:
            w = max(1.2, xs(end) - xs(start) - 0.6)
            parts.append(f'<rect x="{xs(start):.1f}" y="{y:.1f}" width="{w:.1f}" height="18" class="{kinds[kind][1]} span" data-tip="{tip(*lines_)}"/>')
        for x, label in (annotations or {}).get(r, ()):
            parts.append(f'<line x1="{xs(x):.1f}" x2="{xs(x):.1f}" y1="{y - 10:.1f}" y2="{y - 1:.1f}" class="lead"/>')
            parts.append(text(xs(x), y - 13, label, cls="reflabel", anchor="middle" if xs(x) < right - 60 else "end"))
    parts.append("</svg>")
    legend = legend_html([k[0] for k in kinds], [k[1] for k in kinds])
    return figure(fid, title, sub, "".join(parts), legend, table, note)


def tiles(items):
    """Stat tiles: (value, label, sub)."""
    cells = "".join(f'<div class="tile"><div class="big">{esc(v)}</div><div class="lab">{esc(label)}</div><div class="sub">{esc(sub)}</div></div>'
                    for v, label, sub in items)
    return f'<div class="tiles">{cells}</div>'
