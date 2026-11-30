"""Generate the HTML reading edition from the book and its printed reference numbers.

From the repository root, after running latexmk in theory/, refresh the download and HTML with:

    cp theory/main.pdf site/book/option-strategies-practical-guide.pdf
    conda run -n myalpacatrading python -B theory/web/build.py

The generator uses Pandoc on PATH, Beautiful Soup, and latexmk's main.aux, main.toc and main.bbl.
"""

import json
import re
import subprocess
from html import escape
from pathlib import Path

from bs4 import BeautifulSoup
from figures import axis_options, replace_figures

site = Path("site")
theory = Path("theory")
main = (theory / "main.tex").read_text()
payoff_axis = re.search(r"ylabel=\{Profit / loss \(USD\)\},(xmin=.*?),#1\]", main, re.S)
if not payoff_axis:
    raise ValueError("Could not read the default x axis from the LaTeX payoff macro")
payoff_defaults = axis_options(payoff_axis[1])
parts = []
chapter_groups = {}
for part, appendix, stem in re.findall(
    r"^\\(?:part\{([^}]+)\}|(appendix)\b|input\{chapters/([^}]+)\})", main, re.M
):
    if part or appendix:
        parts.append(part or "Appendices")
    elif parts:
        chapter_groups[stem] = len(parts) - 1
    else:
        raise ValueError(f"Chapter {stem} precedes the first book part")
part_numbers = re.findall(
    r"^\\contentsline \{part\}\{([IVXLCDM]+)\\hspace", (theory / "main.toc").read_text(), re.M
)
if parts[-1] != "Appendices" or len(part_numbers) != len(parts) - 1:
    raise ValueError("Book parts disagree with the compiled table of contents")


def chapter_source(stem):
    """Inline the generated TeX before collecting labels and passing text to Pandoc."""
    source = (theory / "chapters" / f"{stem}.tex").read_text()
    source = re.sub(
        r"\\input\{(generated/[\w-]+)\}",
        lambda m: (theory / (m[1] + ".tex")).read_text(),
        source,
    )
    if re.search(r"\\(?:input|include)\b", source):
        raise ValueError(f"Unsupported LaTeX include in {stem}")
    return source


texts = {s: chapter_source(s) for s in chapter_groups}
front = main[main.index(r"\chapter*{Preface}") : main.index(r"\tableofcontents")]
labels = dict(
    re.findall(r"^\\newlabel\{([^}]+)\}\{\{([^}]*)", (theory / "main.aux").read_text(), re.M)
)
owner = {label: s for s, tx in texts.items() for label in re.findall(r"\\label\{([^}]+)", tx)}
biborder = re.findall(r"\\entry\{([^}]+)", (theory / "main.bbl").read_text())
bibnum = {key: i for i, key in enumerate(biborder, 1)}


def soup(raw):
    return BeautifulSoup(raw, "html.parser")


title = "Option Strategies from the Chain"
pdf = "option-strategies-practical-guide.pdf"
size = f"{(site / 'book' / pdf).stat().st_size / 1e6:.2f} MB"
home = soup((site / "index.html").read_text())
chapterdata = {}
strategy_links = []


def grouped_header(doc, table):
    """Move the strike and contract-side labels into a two-level table header."""
    first, row = table.find_all("tr")[:2]
    head = table.thead
    if head is None:
        head = doc.new_tag("thead")
        table.tbody.insert_before(head)
        head.append(first.extract())
    groups = first.find_all(["th", "td"])
    columns = row.find_all("td")
    if not (
        len(groups) == 3
        and not groups[0].get_text(strip=True)
        and columns[0].get_text(strip=True) == "K"
        and sum(int(group["colspan"]) for group in groups[1:]) == len(columns) - 1
    ):
        raise ValueError(f"Unsupported grouped strike headers: {groups}, {columns}")
    for group in groups[1:]:
        group.name = "th"
        group["scope"] = "colgroup"
    for cell in columns:
        cell.name = "th"
    columns[0]["rowspan"] = 2
    groups[0].replace_with(columns[0].extract())
    head.append(row.extract())


def pandoc_html(tex):
    # Permit page-layout markup explicitly. Reject raw commands Pandoc would discard.
    tex = re.sub(r"\\allowbreak\s*", "", tex)
    tex = re.sub(r"\\cmidrule\([lr]+\)\{\d+-\d+\}", "", tex)
    tex = re.sub(r"\\setlength\{\\tabcolsep\}\{[\d.]+pt\}", "", tex)
    tex = re.sub(r"\\(?:centering|scriptsize|small|noindent|addlinespace)\b", "", tex)
    tex = re.sub(
        r"\\resizebox\{\\linewidth\}\{!\}\{(\\begin\{tabular\}.*?\\end\{tabular\})\}",
        r"\1",
        tex,
        flags=re.S,
    )
    reader = ["pandoc", "--fail-if-warnings", "-f", "latex+raw_tex", "-t", "json"]
    ast = subprocess.check_output(reader, input=tex, text=True)

    def check_raw(node):
        if node.get("t") in {"RawInline", "RawBlock"}:
            command = node["c"][1].strip()
            if not re.fullmatch(r"\\(?:quad|(?:cite|(?:eq)?ref)(?:\{[\w:,-]+\})?)", command):
                raise ValueError(f"Unsupported LaTeX: {command}")
        return node

    json.loads(ast, object_hook=check_raw)
    html = subprocess.check_output(
        ["pandoc", "--fail-if-warnings", "-f", "latex", "-t", "html5", "--wrap=none", "--katex"],
        input=tex,
        text=True,
    )
    return soup(html)


def convert(name, tex):
    tex, figures = replace_figures(tex, name, payoff_defaults)
    macro = r"\newcommand{\cue}[1]{\par\textbf{GWTCUE #1}\quad}" + "\n"
    doc = pandoc_html(macro + tex)
    expected_tables = len(re.findall(r"\\begin\{tabularx?\}", tex))
    if len(doc.select("table")) != expected_tables:
        raise ValueError(f"Table count disagrees with LaTeX in {name}: expected {expected_tables}")
    for item in doc.select("strong"):
        if item.get_text().startswith("GWTCUE "):
            item.contents[0].replace_with(item.contents[0][7:])
            item["class"] = "cue"
    prefix = "book/" if name == "front" else ""
    for item in doc.select("a[data-reference]"):
        key = item["data-reference"]
        item["href"] = ("" if owner[key] == name else prefix + owner[key] + ".html") + "#" + key
        item.string = f"({labels[key]})" if item["data-reference-type"] == "eqref" else labels[key]
        del item["data-reference"], item["data-reference-type"]
    for item in doc.select("[data-cites]"):
        keys = sorted(item["data-cites"].split(), key=bibnum.__getitem__)
        links = ", ".join(
            f'<a href="{prefix}bibliography.html#ref-{k}">{bibnum[k]}</a>' for k in keys
        )
        item.replace_with(soup(f'<span class="cite">[{links}]</span>'))
    for item in doc.select(".math"):
        tx = re.sub(r"\\E\b", r"\\mathbb{E}", item.get_text())
        label = re.search(r"\\label\{([^}]+)\}", tx)
        if label:
            key = label[1]
            item["id"] = key
            tx = tx.replace(label[0], "").strip() + r"\tag{" + labels[key] + "}"
        item.string = tx.strip()
    for table in doc.select("table"):
        box = table.parent
        if not box.get("id"):
            box = table.wrap(doc.new_tag("div"))
        box["class"] = "table-scroll"
        box["tabindex"] = "0"
        box["role"] = "region"
        if table.caption:
            key = box["id"]
            table.caption.insert(0, f"Table {labels[key]}. ")
            table.caption["id"] = key + "-caption"
            box["aria-labelledby"] = table.caption["id"]
        elif name == "front":
            box["aria-label"] = "Notation and units"
        else:
            raise ValueError(f"Table in {name} needs a caption")
        if table.tr.select_one("[colspan]"):
            grouped_header(doc, table)
        for cell in table.select("th,td"):
            if cell.name == "th" and not cell.has_attr("scope"):
                cell["scope"] = "col"
            align = cell.attrs.pop("style", "")
            if "right" in align:
                cell["class"] = "num"
            elif "center" in align:
                cell["class"] = "center"
        for row in table.select("tr[class]"):
            del row["class"]
    for token, markup in figures.items():
        found = doc.find(string=token)
        if not found or found.parent.name != "p":
            raise ValueError(f"Missing standalone figure placeholder {token} in {name}")
        if 'id="payoff-' in markup:
            heading = found.find_previous(["h2", "h3"])
            strategy_links.append((name, heading["id"], heading.get_text(" ", strip=True)))
        if "GWTCAPTION" in markup:
            caption = found.parent.find_next_sibling("p")
            if caption is None or not caption.get_text().startswith("GWTCAPTION "):
                raise ValueError(f"Missing LaTeX figure caption for {token}")
            figures[token] = markup.replace(
                "GWTCAPTION", caption.decode_contents().removeprefix("GWTCAPTION ")
            )
            caption.decompose()
        found.parent.replace_with(token)
    markup = str(doc)
    for token, fig in figures.items():
        markup = markup.replace(token, fig)
    return doc, markup


def bibliography():
    csl = json.loads(
        subprocess.check_output(
            ["pandoc", "-f", "biblatex", "-t", "csljson", str(theory / "references.bib")]
        )
    )
    entries = {row["id"]: row for row in csl}
    bibtex = (theory / "references.bib").read_text()
    out = ['<ol class="references">']
    for key in biborder:
        r = entries[key]
        b = r["author"][0]
        author = b["literal"] if "literal" in b else b["given"] + " " + b["family"]
        extra = ""
        if "edition" in r:
            edition = int(r["edition"])
            suffix = {1: "st", 2: "nd", 3: "rd"}.get(edition % 10, "th")
            if 11 <= edition % 100 <= 13:
                suffix = "th"
            extra = f"{edition}{suffix} ed. "
        if "publisher" in r:
            extra += r["publisher"] + ", " + str(r["issued"]["date-parts"][0][0]) + "."
        t = re.search(
            r"@(?:book|manual)\{" + key + r",.*?\btitle=\{(.*?)\},",
            bibtex,
            re.S,
        )[1]
        t = " ".join(t.replace("{", "").replace("}", "").split())
        ref = f"<cite>{escape(t)}</cite>"
        if "URL" in r:
            ref = f'<a href="{r["URL"]}">{ref}</a>'
        out.append(f'<li id="ref-{key}">{escape(author)}. {ref}. {extra}</li>')
    return "\n".join(out + ["</ol>"])


def anchor(s, nested, frag=None):
    return ("" if nested else "book/") + s + ".html" + ("#" + frag if frag else "")


def download(nested):
    link = ("" if nested else "book/") + pdf
    return f'<a class="button primary pdf-button" href="{link}" download>Download PDF · {size}</a>'


def chrome(name, subtitle, contents):
    nested = name != "front"
    pre = "../" if nested else ""
    math_css = math_js = ""
    if soup(contents).select_one(".math"):
        vendor = pre + "vendor/katex/"
        math_css = f'<link rel="stylesheet" href="{vendor}katex.min.css">'
        math_js = f'<script defer src="{vendor}katex.min.js"></script>'
    header = soup(str(home.header))
    footer = soup(str(home.footer))
    for shared in (header, footer):
        for a in shared.select("a[href]"):
            href = a["href"]
            if href.startswith("#"):
                a["href"] = pre + "index.html" + (href if href != "#" else "")
            elif href == "book.html":
                a["href"] = pre + "book.html"
                if shared is header:
                    a["aria-current"] = "location" if nested else "page"
        for img in shared.select("img"):
            img["src"] = pre + img["src"]
    page_title = subtitle + " · " + title if nested else title + " · Gauss World Trader"
    descr = (
        f"{subtitle}. " if nested else ""
    ) + "Executable prices, volatility and risk. A practical guide by Zexun Chen."
    raw = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#183448">
<title>{escape(page_title)}</title>
<meta name="description" content="{escape(descr)}">
<link rel="icon" href="{pre}assets/gauss-mark.png" type="image/png">
{math_css}
<link rel="stylesheet" href="{pre}styles.css">
<script defer src="{pre}menu.js"></script>
{math_js}
<script defer src="{pre}book.js"></script>
</head>
<body class="book-reader">
<a class="skip" href="#main">Skip to content</a>
{header}
<main id="main">
{contents}
</main>
{footer}
</body>
</html>'''
    # Break long tag boundaries only at block elements or when attributes provide whitespace.
    raw = re.sub(
        r"><(?=/?(?:div|thead|tbody|caption|table|li|td|th|tr|ul|ol|header|footer|nav|"
        r"figure|h[123]|p|dl|dt|dd)\b)",
        ">\n<",
        raw,
    )
    raw = re.sub(r"(<a\b[^>]*>.*?</a>)(?=<a\b)", r"\1\n", raw)
    raw = raw.replace('">Documentation</a>', '">\nDocumentation</a>')
    raw = raw.replace('"><cite>Characteristics', '">\n<cite>Characteristics')
    raw = raw.replace('options-disclosure-document">', 'options-disclosure-document"\n>')
    raw = raw.replace("</span><small>", "</span>\n<small>")
    raw = re.sub(r"(?<=>)\n{2,}", "\n", raw)

    # Do not split nonbreaking spaces, which bind quantities and cross-reference labels.
    def wrap(line):
        words = re.split(r"[ \t]+", line.strip())
        lines = [""]
        for word in words:
            if lines[-1] and len(lines[-1]) + 1 + len(word) > 100:
                lines.append(word)
            else:
                lines[-1] += (" " if lines[-1] else "") + word
        return "\n".join(lines)

    raw = "\n".join(wrap(line) for line in raw.splitlines()).strip() + "\n"
    out = site / ("book/" + name + ".html" if nested else "book.html")
    out.write_text(raw)


def chapters(group):
    return [(s, d) for s, d in chapterdata.items() if d[2] == group]


def listchapters(group, nested, current=None):
    rows = []
    for s, (t, num, _, _, _) in chapters(group):
        active = ' aria-current="page"' if s == current else ""
        rows.append(
            f'<li><a href="{anchor(s, nested)}"{active}><span>{num}</span>{escape(t)}</a></li>'
        )
    return '<ul class="chapter-links">' + "\n".join(rows) + "</ul>"


def side(s):
    t, num, g, sub, _ = chapterdata[s]
    rows = [
        '<aside class="reader-rail"><details class="reader-contents" open>',
        '<summary>Contents</summary><nav aria-label="Book contents">',
        '<a class="contents-home" href="../book.html#contents">Full table of contents</a>',
    ]
    if sub:
        rows += ['<p>In this chapter</p><ul class="section-links">']
        rows += [f'<li><a href="#{key}">{escape(name)}</a></li>' for key, name in sub]
        rows.append("</ul>")
    rows += [f"<p>{parts[g]}</p>", listchapters(g, True, s), "</nav></details></aside>"]
    return "\n".join(rows)


def turns(s):
    keys = list(chapterdata)
    idx = keys.index(s)
    links = []
    for previous in (True, False):
        dest = idx + (-1 if previous else 1)
        if 0 <= dest < len(keys):
            target = keys[dest]
            u, t = anchor(target, True), chapterdata[target][0]
        else:
            u, t = "../book.html#contents", "Table of contents"
        label = "Previous" if previous else "Next" if dest < len(keys) else "Return to"
        links.append(f'<a href="{u}"><small>{label}</small>{escape(t)}</a>')
    return '<nav class="page-turns" aria-label="Chapter navigation">' + "\n".join(links) + "</nav>"


def end(nested):
    return (
        '<div class="reader-download"><span>Complete book · Print edition</span>'
        f"{download(nested)}</div>"
    )


def chapter(s):
    t, num, g, sub, body = chapterdata[s]
    section = ("Chapter " + num if num.isdigit() else "Appendix " + num) if num else "Back matter"
    before = f'<p class="chapter-label">{section} <span> / </span> {parts[g]}</p>' if num else ""
    if not num:
        body = '<h1 id="bibliography">Bibliography</h1>' + body
    crumb = '<a class="reader-back" href="../book.html">' + title + "</a>"
    chrome(
        s,
        t,
        f"""<div class="reader-grid wrap">
{side(s)}
<article class="chapter-text">
<div class="reader-toolbar">{crumb}{download(True)}</div>
{before}
{body}
{turns(s)}
{end(True)}
</article>
</div>""",
    )


def entry():
    _, front_html = convert("front", front)
    front_html = front_html.replace('<h1 class="unnumbered"', '<h2 class="unnumbered"').replace(
        "</h1>", "</h2>"
    )
    contents = [
        '<section class="book-index" id="contents"><h2>Contents</h2>'
        '<nav class="front-links" aria-label="Front matter"><a href="#preface">Preface</a>'
        '<a href="#notation">Notation</a></nav><div class="contents-grid">'
    ]
    for g, part in enumerate(parts):
        partname = f"Part {part_numbers[g]} · " if g < len(part_numbers) else ""
        contents += [f"<section><h3>{partname}{part}</h3>", listchapters(g, False), "</section>"]
    contents += [
        '</div><details class="strategy-index"><summary>Find a worked strategy</summary><ul>'
    ]
    for stem, key, name in strategy_links:
        contents.append(f'<li><a href="{anchor(stem, False, key)}">{escape(name)}</a></li>')
    contents += ["</ul></details></section>"]
    first = next(iter(chapter_groups))
    first_link = f'<a class="text-link" href="{anchor(first, False)}">'
    chrome(
        "front",
        "",
        f"""<section class="book-hero wrap">
<div>
<p class="chapter-label">Practical guide · 2026</p>
<h1>Option Strategies<br><em>from the Chain</em></h1>
<p class="book-subtitle">Executable prices, volatility and risk</p>
<p class="book-author">Zexun Chen</p>
<div class="actions"><a class="button primary" href="{anchor(first, False)}">Read chapter 1</a>
{download(False)}</div>
</div>
<img src="book/cover.jpg" width="880" height="1086"
alt="An option chain, a volatility surface and a payoff chart on a trader’s monitors.">
</section>
<div class="wrap reader-front">
{"".join(contents)}
<article class="chapter-text front-text">{front_html}
<div class="actions">{first_link}Read chapter 1 · {escape(chapterdata[first][0])}</a></div>
{end(False)}</article>
</div>""",
    )


def build():
    chapterdata.clear()
    strategy_links.clear()
    for stem, group in chapter_groups.items():
        doc, markup = convert(stem, texts[stem])
        num = labels[doc.h1["id"]]
        sections = [(h["id"], h.get_text(" ", strip=True)) for h in doc.select("h2,h3")]
        chapterdata[stem] = (doc.h1.get_text(), num, group, sections, markup)
    chapterdata["bibliography"] = ("Bibliography", "", len(parts) - 1, [], bibliography())
    entry()
    for stem in chapterdata:
        chapter(stem)
    index = site / "index.html"
    markup, count = re.subn(
        rf'(href="book/{re.escape(pdf)}" download>\s*Download PDF <span>· )[\d.]+ MB',
        lambda m: m[1] + size,
        index.read_text(),
    )
    if count != 1:
        raise ValueError("Expected one book PDF size label on the home page")
    index.write_text(markup)


if __name__ == "__main__":
    build()
