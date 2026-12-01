"""Builds the deployed research paper (docs/index.html) from work/capstone_report.md.

Source conventions (kept plain so the markdown still reads well on GitHub):
  - YAML-ish front matter (title, subtitle, author, affiliation, date, repo)
  - citations as [@key], defined under "## References" as  [@key]: full reference
  - figures as ![Figure N. caption](img/name.png)  -> <figure> with alt text + caption
  - a "Table: Table N. caption" line right after a table -> <figure> with caption
Figures are copied from work/figures/ into docs/img/.
Run from the repo root:  python work/scripts/build_paper.py
"""
import html as htmllib
import re
import shutil
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "work" / "capstone_report.md"
OUT = ROOT / "docs" / "index.html"
FIG_SRC = ROOT / "work" / "figures"
FIG_DST = ROOT / "docs" / "img"

SANS = '-apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
CSS = f"""
:root {{ --ink:#1d2330; --muted:#5b6475; --line:#e3e6ec; --accent:#2f5bd3; --bg:#fcfcfd; --soft:#f3f5f9; }}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
       font: 18px/1.7 Georgia, "Iowan Old Style", "Times New Roman", serif; }}
header.title {{ max-width: 900px; margin: 0 auto; padding: 64px 24px 18px; }}
.kicker {{ font: 600 13px/1.4 {SANS}; text-transform: uppercase; letter-spacing: .08em; color: var(--accent); margin-bottom: 10px; }}
h1 {{ font: 700 40px/1.15 {SANS}; margin: 0 0 10px; letter-spacing: -.015em; }}
.subtitle {{ font: 400 21px/1.4 {SANS}; color: var(--muted); margin: 0 0 26px; }}
.meta {{ display: flex; flex-wrap: wrap; gap: 8px 36px; border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
        padding: 14px 0; font: 14px/1.5 {SANS}; color: var(--muted); }}
.meta b {{ display:block; color: var(--ink); font-weight: 600; text-transform: uppercase; font-size: 11.5px; letter-spacing: .06em; }}
.layout {{ max-width: 900px; margin: 0 auto; padding: 8px 24px 90px; }}
nav.toc {{ font: 14px/1.5 {SANS}; margin: 26px 0 8px; padding: 14px 18px; background: var(--soft); border-radius: 8px; }}
nav.toc b {{ display:block; font-size: 11.5px; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); margin-bottom: 6px; }}
nav.toc ol {{ margin: 0; padding-left: 0; list-style: none; columns: 2; column-gap: 28px; }}
nav.toc li {{ margin: 2px 0; }}
nav.toc a {{ color: var(--ink); text-decoration: none; }}
nav.toc a:hover {{ color: var(--accent); }}
article {{ max-width: 700px; }}
@media (max-width: 560px) {{ nav.toc ol {{ columns: 1; }} }}
@media (min-width: 1180px) {{
  .layout {{ max-width: 1120px; display: grid; grid-template-columns: 220px 700px; gap: 56px; }}
  header.title {{ max-width: 1120px; padding-left: 300px; }}
  nav.toc {{ position: sticky; top: 24px; align-self: start; background: none; padding: 0; margin-top: 40px; }}
  nav.toc ol {{ columns: 1; }}
}}
h2 {{ font: 700 25px/1.3 {SANS}; margin: 52px 0 12px; scroll-margin-top: 16px; }}
h3 {{ font: 700 18px/1.35 {SANS}; margin: 30px 0 8px; }}
p, li {{ margin: 0 0 14px; }}
ul, ol {{ padding-left: 24px; }}
a {{ color: var(--accent); }}
code {{ font: 14.5px/1.4 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background:#eef0f5; padding: 1px 5px; border-radius: 4px; }}
.abstract {{ background: white; border: 1px solid var(--line); border-radius: 10px; padding: 6px 24px 10px; margin-top: 34px; }}
.abstract h2 {{ font-size: 14px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); margin: 16px 0 6px; }}
figure {{ margin: 26px 0 30px; }}
figure img {{ width: 100%; display: block; border: 1px solid var(--line); border-radius: 8px; background: white; }}
figcaption {{ font: 14.5px/1.5 {SANS}; color: var(--muted); margin-top: 8px; }}
figcaption b {{ color: var(--ink); }}
figure.tbl {{ overflow-x: auto; }}
figure.tbl figcaption {{ margin: 0 0 6px; }}
table {{ border-collapse: collapse; width: 100%; font: 14.5px/1.45 {SANS}; }}
th, td {{ border-bottom: 1px solid var(--line); padding: 7px 9px; text-align: left; vertical-align: top; }}
thead th {{ border-bottom: 2px solid var(--ink); font-weight: 600; }}
table.num td:not(:first-child), table.num th:not(:first-child) {{ text-align: right; font-variant-numeric: tabular-nums; }}
sup.cite a {{ text-decoration: none; font: 600 12px {SANS}; }}
ol.refs {{ font: 15px/1.55 {SANS}; padding-left: 28px; }}
ol.refs li {{ margin-bottom: 8px; }}
footer {{ color: var(--muted); font: 13.5px/1.5 {SANS}; margin-top: 60px; border-top: 1px solid var(--line); padding-top: 14px; }}
"""


def split_front_matter(text):
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    meta = {}
    for line in m.group(1).splitlines():
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip()
    return meta, text[m.end():]


def citations(body):
    """Number [@key] by first appearance; return new body and the ordered reference list."""
    head, _, refs_block = body.partition("## References")
    defs = dict(re.findall(r"^\[@([\w\-]+)\]:\s*(.+)$", refs_block, re.M))
    order = []
    for key in re.findall(r"\[@([\w\-]+)\]", head):
        if key not in defs:
            raise SystemExit(f"citation [@{key}] has no reference entry")
        if key not in order:
            order.append(key)
    unused = set(defs) - set(order)
    if unused:
        raise SystemExit(f"references never cited: {sorted(unused)}")

    def sub(m):
        n = order.index(m.group(1)) + 1
        return f'<sup class="cite"><a href="#ref-{m.group(1)}">[{n}]</a></sup>'

    return re.sub(r"\[@([\w\-]+)\]", sub, head), [(k, defs[k]) for k in order]


def figures(html):
    def fig(m):
        alt, src = htmllib.unescape(m.group(1)), m.group(2)
        label, _, rest = alt.partition(". ")
        return (f'<figure><img src="{src}" alt="{htmllib.escape(alt)}">'
                f'<figcaption><b>{label}.</b> {htmllib.escape(rest)}</figcaption></figure>')
    html = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)" ?/?></p>', fig, html)

    def tbl(m):
        table, cap = m.group(1), m.group(2)
        label, _, rest = cap.partition(". ")
        # right-align numeric tables (every body cell after the first column looks numeric)
        ncol = len(re.findall(r"<th[ >]", table)) or 1
        cells = re.findall(r"<td[^>]*>(.*?)</td>", table, flags=re.S)
        numeric = bool(cells) and all(re.fullmatch(r"[\d.\s]+", re.sub(r"</?strong>", "", c))
                                      for i, c in enumerate(cells) if i % ncol)
        if numeric:
            table = table.replace("<table>", '<table class="num">', 1)
        return f'<figure class="tbl"><figcaption><b>{label}.</b> {rest}</figcaption>{table}</figure>'
    return re.sub(r"(<table>.*?</table>)\s*<p>Table: (.*?)</p>", tbl, html, flags=re.S)


def build():
    meta, body = split_front_matter(SRC.read_text())
    body, refs = citations(body)
    md = markdown.Markdown(extensions=["tables", "fenced_code", "attr_list", "md_in_html", "toc"])
    html = md.convert(body)
    html = figures(html)

    # Abstract box: everything from the Abstract heading to the next h2
    html = re.sub(r'(<h2 id="abstract">.*?)(?=<h2 )', r'<section class="abstract">\1</section>', html, count=1, flags=re.S)

    ref_items = "\n".join(f'<li id="ref-{k}">{markdown.markdown(v)[3:-4]}</li>' for k, v in refs)
    html += f'\n<h2 id="references">References</h2>\n<ol class="refs">\n{ref_items}\n</ol>'

    toc = "".join(f'<li><a href="#{t["id"]}">{t["name"]}</a></li>'
                  for t in md.toc_tokens if t["level"] == 2 and t["id"] != "abstract")
    toc += '<li><a href="#references">References</a></li>'

    FIG_DST.mkdir(parents=True, exist_ok=True)
    for name in set(re.findall(r'src="img/([\w\-.]+\.png)"', html)):
        shutil.copy(FIG_SRC / name, FIG_DST / name)

    title, repo = meta["title"], meta["repo"]
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="author" content="{meta['author']}">
<meta name="description" content="{meta['subtitle']}. Predicting which pages break into Google's top 3 next month, built on the FlyRank ML Internship dataset.">
<style>{CSS}</style>
</head>
<body>
<header class="title">
<div class="kicker">Research paper · FlyRank ML Internship</div>
<h1>{title}</h1>
<p class="subtitle">{meta['subtitle']}</p>
<div class="meta">
<div><b>Author</b>{meta['author']}</div>
<div><b>Affiliation</b>{meta['affiliation']}</div>
<div><b>Published</b>{meta['date']}</div>
<div><b>Code &amp; notebooks</b><a href="{repo}">GitHub repository</a></div>
</div>
</header>
<div class="layout">
<nav class="toc" aria-label="Contents"><b>Contents</b><ol>{toc}</ol></nav>
<article>
{html}
<footer>Built on the <a href="https://flyrank.ai">FlyRank ML Internship dataset</a>. This page is generated from
<code>work/capstone_report.md</code> by <code>work/scripts/build_paper.py</code>; source and notebooks at
<a href="{repo}">{repo.replace('https://', '')}</a>.</footer>
</article>
</div>
</body></html>
"""
    OUT.write_text(page)
    (ROOT / "docs" / ".nojekyll").write_text("")
    print("wrote", OUT.relative_to(ROOT), f"({len(refs)} references, {html.count('<figure>')} figures, "
          f"{html.count('figure class=\"tbl\"')} tables)")


if __name__ == "__main__":
    build()
