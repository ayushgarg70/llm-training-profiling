"""Look up the two offline reports and run records with the Python standard library."""
import argparse
import csv
import html
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EDITIONS = ("report", "lab")


def plain(fragment):
    """Retain table columns and the numerator/denominator in displayed equations."""
    text = re.sub(r'<svg\b.*?</svg>|<span class="n">.*?</span>', '', fragment, flags=re.S)
    text = re.sub(r'<span class="frac">\s*<span>(.*?)</span>\s*<span>(.*?)</span>\s*</span>',
                  r'(\1) / (\2)', text, flags=re.S)
    text = text.replace('<sub>', '_').replace('<sup>', '^')
    text = re.sub(r'</(?:th|td)>', ' | ', text)
    text = re.sub(r'</(?:p|tr|h[1-6]|div|li|dd|dt|summary|figcaption|strong)>|<br\s*/?>',
                  lambda m: ' ' if m[0] == '</strong>' else '\n', text)
    text = html.unescape(re.sub(r'<[^>]+>', '', text))
    lines = [' '.join(line.split()).removesuffix(' |') for line in text.splitlines()]
    return '\n'.join(line for line in lines if line)


def entries(edition, figures=False):
    """Split at stable report anchors. The appendix notes and run table have their own files."""
    body = (ROOT / f'docs/{edition}/index.html').read_text().split('<main>', 1)[1].split('</main>', 1)[0]
    body = body.split('<details class="app"', 1)[0]
    if figures:
        for match in re.finditer(r'<figure [^>]*id="fig-([^"]+)".*?</figure>', body, re.S):
            yield match[1], plain(match[0])
        return
    headings = list(re.finditer(r'<h[12] id="([^"]+)">', body))
    for i, match in enumerate(headings):
        end = headings[i+1].start() if i+1 < len(headings) else len(body)
        yield match[1], plain(body[match.start():end])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--list', action='store_true', help='section and figure keys')
    options.add_argument('--run', metavar='RUN_ID', help='exact CSV record, including blank fields')
    options.add_argument('--section', metavar='EDITION:ID', help='section with the data under each chart')
    options.add_argument('--figure', metavar='EDITION:ID', help='caption and plotted data')
    options.add_argument('--search', metavar='PHRASE', help='case-insensitive text in both report bodies')
    args = parser.parse_args(argv)
    if args.run:
        with (ROOT / 'data/runs.csv').open(newline='') as handle:
            records = csv.DictReader(handle)
            for row in records:
                if row['run_id'] == args.run:
                    print(f'data/runs.csv:{records.line_num}')
                    print(json.dumps(row, indent=2))
                    return
        parser.error(f'Unknown run {args.run!r}. Check data/runs.csv for the complete ID.')
    if args.list:
        for edition in EDITIONS:
            for figures in (False, True):
                for key, content in entries(edition, figures):
                    flag = '--figure' if figures else '--section'
                    print(f'{flag} {edition}:{key}  {content.splitlines()[0]}')
        return
    if args.search is not None:
        if not args.search.strip():
            parser.error('Enter a non-empty phrase')
        found = False
        for edition in EDITIONS:
            for key, content in entries(edition):
                for line in content.splitlines():
                    if args.search.casefold() in line.casefold():
                        print(f'docs/{edition}/index.html#{key}  {line}')
                        found = True
        if not found:
            parser.error('No match in the report bodies. Check GUIDE.md and notes/ for further detail.')
        return
    edition, _, key = (args.section if args.section is not None else args.figure).partition(':')
    if edition not in EDITIONS:
        parser.error('Specify report:ID or lab:ID. Use --list to find keys.')
    figures = args.figure is not None
    if figures:
        key = key.removeprefix('fig-')
    for name, content in entries(edition, figures):
        if name == key:
            prefix = 'fig-' if figures else ''
            print(f'docs/{edition}/index.html#{prefix}{key}')
            print(content)
            if key == 'appendix':
                print('See data/runs.csv and notes/*.md for the full appendices.')
            return
    parser.error(f'Unknown key {key!r}. Use --list to find keys.')


if __name__ == '__main__':
    main()
