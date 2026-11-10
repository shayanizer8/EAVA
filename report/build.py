"""Assemble the FYP report from report/src into report/build/report.html.

Chapters are plain HTML fragments. The first line of each file names it:
    <!-- chapter: Title -->        numbered chapter
    <!-- unnumbered: Title -->     unnumbered back matter (bibliography)
Inside a chapter, <h2>/<h3>/<h4> are numbered automatically (an optional id="..." makes
them referable), <figure id="..."> and <table id="..."> are numbered per chapter from their
<figcaption>/<caption>, and {{fig:id}}, {{tab:id}}, {{sec:id}}, {{chap:file-stem}} become
"Figure 5.2", "Table 4.1", "Section 6.3", "Chapter 7". front.html holds the title pages and
the {{TOC}}, {{LOF}} and {{LOT}} placeholders. The PDF is rendered from the output with
Paged.js in Chromium (see render.js).
"""

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
SRC, OUT = ROOT / "src", ROOT / "build"
HEADING = re.compile(r'<h([234])(?: id="([^"]+)")?>(.*?)</h\1>', re.S)
FLOAT = re.compile(r'<(figure|table)\b([^>]*?)\bid="([^"]+)"')
CAPTION = re.compile(r"<(figcaption|caption)>(.*?)</\1>", re.S)
REF = re.compile(r"\{\{(fig|tab|sec|chap):([^}]+)\}\}")


SVG = re.compile(r"<svg\b(.*?)</svg>", re.S)
STYLE = re.compile(r"<style>(.*?)</style>", re.S)


def scope_svg_styles(text: str) -> str:
    """Inline <style> in an SVG applies to the whole page; prefix its selectors with the
    SVG's own id so a diagram's classes cannot restyle the rest of the report."""
    count = 0

    def per_svg(m: re.Match) -> str:
        nonlocal count
        count += 1
        sid = f"svg{count}"

        def prefix(style: re.Match) -> str:
            rules = re.sub(
                r"([^{}]+)\{",
                lambda r: ",".join(f"#{sid} {s.strip()}" for s in r.group(1).split(",")) + "{",
                style.group(1),
            )
            return f"<style>{rules}</style>"

        return f'<svg id="{sid}"' + STYLE.sub(prefix, m.group(1)) + "</svg>"

    return SVG.sub(per_svg, text)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>", "", text).lower()).strip("-")[:60]


def plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def main() -> int:
    files = sorted(p for p in SRC.glob("*.html") if p.name != "front.html")
    labels: dict[str, str] = {}
    toc, lof, lot, bodies = [], [], [], []
    chapter = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        first, _, body = text.partition("\n")
        match = re.match(r"<!-- (chapter|unnumbered): (.+?) -->", first)
        if not match:
            raise SystemExit(f"{path.name}: first line must name the chapter")
        kind, title = match.groups()
        chap_id = f"ch-{path.stem}"
        if kind == "chapter":
            chapter += 1
            labels[f"chap:{path.stem}"] = f"Chapter {chapter}"
            running = f"CHAPTER {chapter}. {title.upper()}"
            head = (f'<h1 class="chapter-title" id="{chap_id}" data-running="{html.escape(running)}">'
                    f'<span class="chap-label">Chapter {chapter}</span>{title}</h1>')
            toc.append((1, f"{chapter}", title, chap_id))
        else:
            head = (f'<h1 class="chapter-title" id="{chap_id}" '
                    f'data-running="{html.escape(title.upper())}">{title}</h1>')
            toc.append((1, "", title, chap_id))

        counters = [0, 0, 0]

        def number_heading(m: re.Match) -> str:
            level, given_id, inner = int(m.group(1)), m.group(2), m.group(3)
            counters[level - 2] += 1
            for i in range(level - 1, 3):
                counters[i] = 0
            num = ".".join(str(n) for n in [chapter, *counters[: level - 1]])
            hid = given_id or f"s{num.replace('.', '-')}-{slug(inner)}"
            if given_id:
                labels[f"sec:{given_id}"] = f"Section {num}"
            if level <= 3:
                toc.append((level, num, inner, hid))
            return f'<h{level} id="{hid}"><span class="secnum">{num}</span>{inner}</h{level}>'

        if kind == "chapter":
            body = HEADING.sub(number_heading, body)

        # Number figures and tables in order of appearance, then their captions.
        counts = {"figure": 0, "table": 0}
        order = []
        for m in FLOAT.finditer(body):
            tag, fid = m.group(1), m.group(3)
            counts[tag] += 1
            word = "Figure" if tag == "figure" else "Table"
            label = f"{word} {chapter}.{counts[tag]}"
            key = ("fig:" if tag == "figure" else "tab:") + fid
            if key in labels:
                raise SystemExit(f"duplicate id {fid}")
            labels[key] = label
            order.append((tag, fid, label))
        captions = iter(order)

        def number_caption(m: re.Match) -> str:
            tag, fid, label = next(captions)
            expected = "figcaption" if tag == "figure" else "caption"
            if m.group(1) != expected:
                raise SystemExit(f"{path.name}: caption order mismatch at {fid}")
            (lof if tag == "figure" else lot).append((label, plain(m.group(2)), fid))
            return f"<{expected}><b>{label}:</b> {m.group(2)}</{expected}>"

        body = CAPTION.sub(number_caption, body)
        first = " first-chapter" if not bodies else ""
        bodies.append(f'<section class="chapter{first}">{head}\n{body}</section>')

    def resolve(text: str) -> str:
        def sub(m: re.Match) -> str:
            key = f"{m.group(1)}:{m.group(2)}"
            if key not in labels:
                raise SystemExit(f"unresolved reference {{{{{key}}}}}")
            return labels[key]
        return REF.sub(sub, text)

    def entries(items, cls="") -> str:
        rows = []
        for level, num, title, target in items:
            label = f'<span class="num">{num}</span>' if num else ""
            rows.append(
                f'<li class="l{level} {cls}"><span class="t">{label}{plain(title)}</span>'
                f'<span class="dots"></span><a class="p" href="#{target}"></a></li>'
            )
        return '<ul class="toc">' + "".join(rows) + "</ul>"

    front_toc = [(1, "", "List of Figures", "front-lof"), (1, "", "List of Tables", "front-lot")]
    toc_html = entries(front_toc, "front") + entries(toc)
    lof_html = entries([(2, label.split()[1], cap, fid) for label, cap, fid in lof])
    lot_html = entries([(2, label.split()[1], cap, fid) for label, cap, fid in lot])
    front = (SRC / "front.html").read_text(encoding="utf-8")
    front = front.replace("{{TOC}}", toc_html).replace("{{LOF}}", lof_html).replace("{{LOT}}", lot_html)

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Emotion-Aware Voice Agents - FYP Report</title>
<link rel="stylesheet" href="../assets/report.css">
<script>window.PagedConfig = {{ after: () => {{ window.__pagedDone = true; }} }};</script>
<script src="../assets/paged.polyfill.min.js"></script>
</head><body>
{resolve(front)}
{scope_svg_styles(resolve(chr(10).join(bodies)))}
</body></html>"""
    OUT.mkdir(exist_ok=True)
    (OUT / "report.html").write_text(document, encoding="utf-8")
    print(f"{chapter} chapters, {len(lof)} figures, {len(lot)} tables -> {OUT / 'report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
