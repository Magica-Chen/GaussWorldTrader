"""Produce the web edition's static figures directly from the plotted LaTeX data."""

import math
import re
import textwrap
from html import escape
from itertools import pairwise
from pathlib import Path

TEAL = "#237f80"
NAVY = "#183448"
OCHRE = "#975127"
BAND = "#54717c"
GRID = "#dce5e8"
PAIR = re.compile(r"\(([-.\d]+),([-.\d]+)\)")
CHART = re.compile(
    r"\\paychart(?:\[([^\]]*)\])?\{([^{}]+)\}\{\s*%?\s*((?:\s*\([-.\d]+,[-.\d]+\))+)\s*\}"
)
FIGURE = re.compile(r"\\begin\{figure\}.*?\\end\{figure\}", re.S)


def plain(tex):
    """Readable equivalents for the short mathematical labels used in these plots."""
    subs = {
        r"\$": "USD_SIGN",
        r"\%": "%",
        r"\&": "&",
        r"\mathrm{Cr}": "Cr",
        r"\sigma_{\rm mark}": "mark IV",
        r"\sigma": "σ",
        r"\Gamma": "Γ",
        r"\nu_{\rm pt}": "ν (per point)",
        r"|\Theta_{\rm day}|": "|daily Θ|",
        "S_{T_1}": "Sₜ₁",
        "S_{T_2}": "Sₜ₂",
        "S_T": "Sₜ",
        "C_a": "call ask",
        "C_b": "call bid",
        "P_a": "put ask",
        "P_b": "put bid",
        "---": "—",
        "``": "“",
        "''": "”",
    }
    for source, replacement in subs.items():
        tex = tex.replace(source, replacement)
    value = " ".join(tex.replace("$", "").replace("USD_SIGN", "$").split())
    if any(char in value for char in "\\{}"):
        raise ValueError(f"Unsupported LaTeX in figure label: {tex}")
    return value


def path_from_coords(raw):
    points = PAIR.findall(raw)
    if not points or PAIR.sub("", raw).strip():
        raise ValueError(f"Invalid figure coordinates: {raw}")
    return points


def tick_step(v):
    scale = 10 ** math.floor(math.log10(v))
    return min((m * scale for m in (1, 2, 2.5, 5, 10)), key=lambda step: abs(step - v))


def number(x):
    return f"{x:,.8g}".replace("-", "−")


def text_at(x, y, value, anchor="middle", size=13):
    return (
        f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}">'
        f"{escape(value)}</text>"
    )


def plot_svg(key, title, xlabel, ylabel, curves, xlim, ylim, xticks, yticks, legends):
    left, right, top, bottom = 54, 398, 33, 166
    xscale = (right - left) / (xlim[1] - xlim[0])
    yscale = (bottom - top) / (ylim[0] - ylim[1])
    xoffset = left - xlim[0] * xscale
    yoffset = bottom - ylim[0] * yscale
    height = 222 + len(legends) * 26
    desc = f"Horizontal axis: {xlabel}. Vertical axis: {ylabel}."
    if legends:
        desc += " Series: " + ", ".join(legends) + "."
    else:
        desc += (
            " Plotted (spot, P/L) pairs: " + ", ".join(f"({x}, {y})" for x, y in curves[0][0]) + "."
        )
    out = [
        f'<svg viewBox="0 0 420 {height}" width="100%" role="img"',
        f' aria-labelledby="{key}-title {key}-desc" xmlns="http://www.w3.org/2000/svg">',
        f'<title id="{key}-title">{escape(title)}</title>',
        f'<desc id="{key}-desc">{escape(desc)}</desc>',
        f'<g font-family="system-ui, sans-serif" fill="{NAVY}">',
        text_at(left, 18, ylabel, "start", 14),
    ]
    for x in xticks:
        pos = x * xscale + xoffset
        out += [
            f'<path d="M{pos:.3f},{top}V{bottom}" stroke="{GRID}"/>',
            text_at(pos, bottom + 20, number(x)),
        ]
    for y in yticks:
        pos = y * yscale + yoffset
        out += [
            f'<path d="M{left},{pos:.3f}H{right}" stroke="{GRID}"/>',
            text_at(left - 8, pos + 4, number(y), "end"),
        ]
    if ylim[0] < 0 < ylim[1]:
        out.append(
            f'<path d="M{left},{yoffset:.3f}H{right}" stroke="{BAND}" stroke-dasharray="4 3"/>'
        )
    out.append(text_at((left + right) / 2, 208, xlabel, size=14))
    transform = f"matrix({xscale:.12g} 0 0 {yscale:.12g} {xoffset:.12g} {yoffset:.12g})"
    out.append(
        f'<defs><clipPath id="{key}-plot"><rect x="{left}" y="{top}" '
        f'width="{right - left}" height="{bottom - top}"/></clipPath></defs>'
    )
    out.append(f'<g clip-path="url(#{key}-plot)"><g transform="{transform}" fill="none">')
    for points, color, dashed in curves:
        data = " ".join(f"{x},{y}" for x, y in points)
        out += [
            f'<polyline stroke="{color}" stroke-width="2.5" stroke-linejoin="round"',
            ' vector-effect="non-scaling-stroke"' + (' stroke-dasharray="5 4"' if dashed else ""),
            f' points="{data}"/>',
        ]
    out.append("</g></g>")
    for i, (label, (color, dashed)) in enumerate(legends.items()):
        x, y = left, 234 + i * 26
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        out += [
            f'<path d="M{x},{y}h18" stroke="{color}" stroke-width="2.5"{dash}/>',
            text_at(x + 24, y + 4, label, "start", 13),
        ]
    out += ["</g></svg>"]
    return "\n".join(out)


def figure_html(key, caption, svg):
    return (
        f'<figure class="book-figure" id="{key}">\n{svg}\n'
        f"<figcaption>{escape(caption)}</figcaption>\n</figure>"
    )


def axis_options(raw):
    options = {}
    for part in re.split(r",\s*(?![^{}]*\})", raw.strip()):
        key, sep, value = part.strip().partition("=")
        if not sep or key in options:
            raise ValueError(f"Invalid or duplicate axis option: {part}")
        options[key] = value
    return options


def x_axis(options):
    low, high = float(options["xmin"]), float(options["xmax"])
    ticks = re.fullmatch(r"\{([^{}]+)\}", options["xtick"])
    if not ticks:
        raise ValueError(f"Unsupported x ticks: {options['xtick']}")
    xs = [float(tick) for tick in ticks[1].split(",")]
    if not low < high or not all(low <= x <= high for x in xs) or xs != sorted(set(xs)):
        raise ValueError(f"Invalid x range or ticks: {options}")
    return (low, high), xs


def payoff(match, key, title, defaults):
    options = axis_options(match[1]) if match[1] else {}
    if extra := (defaults.keys() | options.keys()) - {"xmin", "xmax", "xtick"}:
        raise ValueError(f"Unsupported payoff axis options: {sorted(extra)}")
    xlim, xticks = x_axis(defaults | options)
    xlabel = plain(match[2])
    if " — " in xlabel:
        xlabel, title = xlabel.split(" — ")
    points = path_from_coords(match[3])
    ys = [float(y) for _, y in points] + [0]
    step = tick_step((max(ys) - min(ys)) / 4)
    ticks = [i * step for i in range(math.floor(min(ys) / step), math.ceil(max(ys) / step) + 1)]
    svg = plot_svg(
        key,
        title,
        xlabel,
        "Profit / loss (USD)",
        [(points, TEAL, False)],
        xlim,
        (ticks[0], ticks[-1]),
        xticks,
        ticks,
        {},
    )
    return figure_html(key, title, svg)


def workflow_svg(key, block):
    labels = re.findall(r"\\node\[.*?\] \(s(\d+)\) \{(.*?)\};", block, flags=re.S)
    if [int(i) for i, _ in labels] != list(range(1, 9)):
        raise ValueError("Expected eight numbered stages in the workflow diagram")
    ordered = [[plain(s) for s in text.split(r"\\")] for _, text in labels]
    caption = " → ".join(" ".join(lines) for lines in ordered)
    out = [
        '<svg viewBox="0 0 420 279" width="100%" role="img"',
        f' aria-labelledby="{key}-title {key}-desc" xmlns="http://www.w3.org/2000/svg">',
        f'<title id="{key}-title">Eight-stage option workflow</title>',
        f'<desc id="{key}-desc">{escape(caption)}</desc>',
        '<defs><marker id="flow-arrow" viewBox="0 0 8 8" refX="7" refY="4"',
        ' markerWidth="5" markerHeight="5" orient="auto">',
        f'<path d="M0,0 8,4 0,8z" fill="{TEAL}"/></marker></defs>',
        f'<g font-family="system-ui, sans-serif" fill="{NAVY}">',
    ]
    coords = []
    for index, lines in enumerate(ordered):
        row, col = divmod(index, 2)
        x = (10, 231)[col if row % 2 == 0 else 1 - col]
        y = 4 + row * 73
        coords.append((x, y))
        out += [
            f'<rect x="{x}" y="{y}" width="178" height="53" rx="5" fill="#eaf3f2" stroke="{TEAL}"/>'
        ]
        out += [text_at(x + 89, y + 22 + i * 18, line, size=15) for i, line in enumerate(lines)]
    for (x1, y1), (x2, y2) in pairwise(coords):
        if y1 == y2:
            d = f"M{x1 + 178},{y1 + 26}H{x2 - 3}" if x2 > x1 else f"M{x1},{y1 + 26}H{x2 + 181}"
        else:
            d = f"M{x1 + 89},{y1 + 53}V{y2 - 3}"
        out += [f'<path d="{d}" stroke="{TEAL}" stroke-width="2" marker-end="url(#flow-arrow)"/>']
    return "\n".join(out + ["</g></svg>"])


def tikz_figure(block):
    key = re.search(r"\\label\{([^}]+)\}", block)[1]
    if key == "fig:workflow":
        return figure_html(key, "GWTCAPTION", workflow_svg(key, block))
    axis = re.search(r"\\begin\{axis\}\[(.*?)\]\s*(.*?)\\end\{axis\}", block, re.S)
    if not axis or key not in {"fig:iv-surface", "fig:greeks-dte"}:
        raise ValueError(f"Unsupported TikZ figure: {key}")
    opts = axis_options(axis[1])
    layout = {
        "width",
        "height",
        "grid",
        "grid style",
        "tick label style",
        "label style",
        "legend pos",
        "legend style",
    }
    axes = {"xmin", "xmax", "xtick", "ymin", "ymax", "xlabel", "ylabel"}
    if extra := opts.keys() - layout - axes:
        raise ValueError(f"Unsupported figure axes in {key}: {sorted(extra)}")
    xlim, xticks = x_axis(opts)
    ymin, ymax = float(opts["ymin"]), float(opts["ymax"])
    step = tick_step((ymax - ymin) / 4)
    yticks = [i * step for i in range(math.ceil(ymin / step), math.floor(ymax / step) + 1)]
    curves, legends = [], {}
    plot = re.compile(
        r"\\addplot\[([^\]]+)\]\s+coordinates\s*\{([^}]+)\};"
        r"(?:\s*\\addlegendentry\{([^\n]+)\})?\s*"
    )
    rest = axis[2].strip()
    while rest:
        series = plot.match(rest)
        if not series:
            raise ValueError(f"Unsupported series in {key}: {rest[:100]}")
        style = series[1].split(",")
        color = {"pine": TEAL, "ochre": OCHRE, "pine!55": BAND}[style[0]]
        style_pattern = (
            r"dashed|very thick|no marks|forget plot|mark=(?:square|triangle)?\*|mark size=[\d.]+pt"
        )
        for option in style[1:]:
            if not re.fullmatch(style_pattern, option):
                raise ValueError(f"Unsupported plot style in {key}: {option}")
        dashed = "dashed" in style
        curves.append((path_from_coords(series[2]), color, dashed))
        if series[3]:
            legends[plain(series[3])] = (color, dashed)
        rest = rest[series.end() :]
    xlabel, ylabel = (
        plain(opts[k].removeprefix("{").removesuffix("}")) for k in ("xlabel", "ylabel")
    )
    svg = plot_svg(key, ylabel, xlabel, ylabel, curves, xlim, (ymin, ymax), xticks, yticks, legends)
    return figure_html(key, "GWTCAPTION", svg)


def replace_figures(tex, chapter, defaults):
    chapter = Path(chapter).stem
    replaced = {}

    def register(markup):
        token = f"GWTFIGUREX{chapter.upper()}X{len(replaced) + 1}X"
        if not token.isalnum():
            raise ValueError(f"Invalid figure placeholder for chapter {chapter}: {token}")
        replaced[token] = "\n".join(
            wrapped
            for line in markup.splitlines()
            for wrapped in textwrap.wrap(
                line, width=98, break_long_words=False, break_on_hyphens=False
            )
        )
        return f"\n\n{token}\n\n"

    def strategy(match):
        headings = re.findall(r"^\\(?:sub)?section\{([^{}]+)\}", tex[: match.start()], re.M)
        if not headings:
            raise ValueError(f"Payoff chart without a strategy heading in {chapter}")
        key = f"payoff-{chapter}-{len(replaced) + 1}"
        return register(payoff(match, key, plain(headings[-1]), defaults))

    def figure(match):
        caption = re.search(r"\\caption\{(.*?)\}\s*\\label", match[0], re.S)
        if not caption:
            raise ValueError(f"Figure without a caption in {chapter}")
        return register(tikz_figure(match[0])) + "GWTCAPTION " + caption[1] + "\n\n"

    tex = CHART.sub(strategy, tex)
    tex = FIGURE.sub(figure, tex)
    if r"\paychart" in tex or r"\begin{figure}" in tex:
        raise ValueError(f"Unconverted chart or figure in {chapter}")
    return tex, replaced
