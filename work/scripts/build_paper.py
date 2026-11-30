"""Builds the deployed research paper (docs/index.html) from work/capstone_report.md.

Figures referenced as img/<name>.png are copied from work/figures/ into docs/img/.
Run from the repo root:  python work/scripts/build_paper.py
"""
import re
import shutil
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "work" / "capstone_report.md"
OUT = ROOT / "docs" / "index.html"
FIG_SRC = ROOT / "work" / "figures"
FIG_DST = ROOT / "docs" / "img"

CSS = """
:root { --ink:#1d2330; --muted:#5b6475; --line:#e3e6ec; --accent:#2f5bd3; --bg:#fbfbfd; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font: 17px/1.65 Georgia, "Iowan Old Style", "Times New Roman", serif; }
main { max-width: 760px; margin: 0 auto; padding: 56px 22px 80px; }
h1 { font: 700 34px/1.2 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; margin: 0 0 6px; letter-spacing:-.01em; }
.byline { color: var(--muted); font: 15px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; margin-bottom: 28px; }
h2 { font: 700 22px/1.3 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; margin: 44px 0 10px;
     padding-top: 18px; border-top: 1px solid var(--line); }
h3 { font: 700 17px/1.3 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; margin: 26px 0 6px; }
p, li { margin: 0 0 12px; }
a { color: var(--accent); }
code { font: 14px/1.4 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background:#eef0f5; padding: 1px 5px; border-radius: 4px; }
table { border-collapse: collapse; width: 100%; margin: 14px 0 20px;
        font: 14.5px/1.4 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
th, td { border-bottom: 1px solid var(--line); padding: 7px 8px; text-align: left; }
th { background: #f1f3f8; }
td:not(:first-child), th:not(:first-child) { text-align: right; }
img { max-width: 100%; display: block; margin: 16px auto 4px; border: 1px solid var(--line); border-radius: 6px; background: white; }
.caption, em.caption { display:block; text-align:center; color: var(--muted); font-size: 14px; margin-bottom: 18px; }
blockquote { margin: 18px 0; padding: 12px 16px; background: #f1f4fb; border-left: 3px solid var(--accent); }
.abstract { background: white; border: 1px solid var(--line); border-radius: 8px; padding: 18px 20px; }
footer { color: var(--muted); font-size: 14px; margin-top: 50px; }
"""


def build():
    text = SRC.read_text()
    title = re.search(r"^# (.+)$", text, re.M).group(1).strip()
    body = re.sub(r"^# .+\n", "", text, count=1, flags=re.M)
    html = markdown.markdown(body, extensions=["tables", "fenced_code", "attr_list", "md_in_html"])
    FIG_DST.mkdir(parents=True, exist_ok=True)
    for name in set(re.findall(r'src="img/([\w\-.]+\.png)"', html)):
        shutil.copy(FIG_SRC / name, FIG_DST / name)
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="Predicting which pages break into Google's top 3 next month: a leakage-checked, time-aware ML study on the FlyRank internship warehouse.">
<style>{CSS}</style>
</head>
<body><main>
<h1>{title}</h1>
{html}
</main></body></html>
"""
    OUT.write_text(page)
    (ROOT / "docs" / ".nojekyll").write_text("")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    build()
