"""
Small SVG chart writer for the README figures.

Each chart is written twice, once for GitHub's light theme and once for its
dark theme, and the README picks one with <picture>. The charts animate once
when they load (lines draw in, bars grow) and stay still for anyone whose
system asks for reduced motion.
"""

from html import escape
from pathlib import Path

FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"

THEMES = {
    "light": {
        "bg": "#ffffff", "border": "#d0d7de", "text": "#1f2328", "muted": "#59636e",
        "grid": "#eaeef2", "axis": "#afb8c1", "neutral": "#8c959f", "ref": "#8c959f",
        "series": ["#257de0", "#f47230", "#00b894"],
        "neg": "#257de0", "pos": "#ec4647",
    },
    "dark": {
        "bg": "#0d1117", "border": "#30363d", "text": "#e6edf3", "muted": "#9198a1",
        "grid": "#21262d", "axis": "#3d444d", "neutral": "#6e7681", "ref": "#6e7681",
        "series": ["#338ced", "#e76624", "#00a888"],
        "neg": "#338ced", "pos": "#eb6263",
    },
}

STYLE = """
.draw{stroke-dasharray:1;animation:draw 1.8s cubic-bezier(.4,0,.2,1) both}
.growx{transform-box:fill-box;transform-origin:left center;animation:growx .9s cubic-bezier(.4,0,.2,1) both}
.growl{transform-box:fill-box;transform-origin:right center;animation:growx .9s cubic-bezier(.4,0,.2,1) both}
.growy{transform-box:fill-box;transform-origin:center bottom;animation:growy .9s cubic-bezier(.4,0,.2,1) both}
.fade{animation:fade .6s ease-out both}
.pulse{transform-box:fill-box;transform-origin:center;animation:pulse 2.4s ease-out 2s infinite}
@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
@keyframes growx{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes growy{from{transform:scaleY(0)}to{transform:scaleY(1)}}
@keyframes fade{from{opacity:0}to{opacity:1}}
@keyframes pulse{0%{transform:scale(1);opacity:.55}80%,100%{transform:scale(3.2);opacity:0}}
@media (prefers-reduced-motion:reduce){*{animation:none!important}}
"""


def fmt(v, nd=1):
    return f"{v:.{nd}f}"


def signed(v, nd=2):
    """Signed number with a true minus sign; zero has no sign."""
    s = f"{abs(v):.{nd}f}"
    if float(s) == 0:
        return "0"
    return ("+" if v > 0 else "\u2212") + s


class Chart:
    def __init__(self, width, height, theme, title, subtitle="", note=""):
        self.w, self.h, self.t = width, height, THEMES[theme]
        self.parts = []
        t = self.t
        self.add(f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10" '
                 f'fill="{t["bg"]}" stroke="{t["border"]}"/>')
        self.text(24, 34, title, size=17, weight=600)
        if subtitle:
            self.text(24, 56, subtitle, size=13, color=t["muted"])
        if note:
            self.text(24, height - 16, note, size=11.5, color=t["muted"])

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=12, color=None, weight=400, anchor="start", cls="", delay=None, halo=False):
        c = color or self.t["text"]
        extra = f' class="{cls}"' if cls else ""
        if halo:
            extra += f' stroke="{self.t["bg"]}" stroke-width="4" stroke-linejoin="round" paint-order="stroke"'
        if delay is not None:
            extra += f' style="animation-delay:{delay:.2f}s"'
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{c}" font-weight="{weight}" '
                 f'text-anchor="{anchor}"{extra}>{escape(s)}</text>')

    def svg(self, label):
        body = "\n".join(self.parts)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                f'width="{self.w}" height="{self.h}" role="img" aria-label="{escape(label)}" '
                f'font-family="{FONT}">\n<title>{escape(label)}</title>\n<style>{STYLE}</style>\n{body}\n</svg>\n')


def _legend(c, x, y, items, gap=26):
    """Legend rows: (colour, label, value or ''). Returns the y after the last row."""
    for i, (col, label, value) in enumerate(items):
        yy = y + i * gap
        c.add(f'<rect x="{x}" y="{yy - 9}" width="14" height="4" rx="2" fill="{col}"/>')
        c.text(x + 22, yy - 3, label, size=12.5)
        if value:
            c.text(x + 22, yy + 13, value, size=12, color=c.t["muted"])
    return y + len(items) * gap


def roc_chart(theme, title, subtitle, note, models, label):
    """models: list of dicts with name, auc_text, roc [{x, y}], selected."""
    c = Chart(800, 500, theme, title, subtitle, note)
    t = c.t
    x0, y0, size = 76, 82, 330
    def px(v): return x0 + v * size
    def py(v): return y0 + size - v * size
    for k in range(6):
        v = k / 5
        c.add(f'<line x1="{px(0)}" y1="{py(v):.1f}" x2="{px(1)}" y2="{py(v):.1f}" stroke="{t["grid"]}"/>')
        c.add(f'<line x1="{px(v):.1f}" y1="{py(0)}" x2="{px(v):.1f}" y2="{py(1)}" stroke="{t["grid"]}"/>')
        c.text(x0 - 10, py(v) + 4, fmt(v), size=11.5, color=t["muted"], anchor="end")
        c.text(px(v), py(0) + 18, fmt(v), size=11.5, color=t["muted"], anchor="middle")
    c.add(f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(1)}" y2="{py(0)}" stroke="{t["axis"]}"/>')
    c.add(f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(1)}" y2="{py(1)}" stroke="{t["ref"]}" '
          f'stroke-dasharray="5 5"/>')
    c.text(px(0.62), py(0.52), "chance", size=11.5, color=t["muted"])
    c.text(px(0.5), py(0) + 38, "False positive rate", size=12, color=t["muted"], anchor="middle")
    c.add(f'<text transform="translate({x0 - 46},{py(0.5)}) rotate(-90)" font-size="12" '
          f'fill="{t["muted"]}" text-anchor="middle">True positive rate</text>')
    order = sorted(range(len(models)), key=lambda i: models[i]["selected"])
    for i in order:
        m = models[i]
        d = "M" + " L".join(f"{px(p['x']):.1f},{py(p['y']):.1f}" for p in m["roc"])
        col = t["series"][i]
        c.add(f'<path d="{d}" pathLength="1" class="draw" style="animation-delay:{0.25 * i:.2f}s" '
              f'fill="none" stroke="{col}" stroke-width="{2.5 if m["selected"] else 2}" '
              f'stroke-linejoin="round"/>')
    items = [(t["series"][i], m["name"] + (" (deployed)" if m["selected"] else ""), m["auc_text"])
             for i, m in enumerate(models)]
    _legend(c, 470, 110, items, gap=46)
    return c.svg(label)


def gains_chart(theme, title, subtitle, note, curve, marks, label, what):
    """curve: [[pct_customers, pct_captured]]; marks: list of (x, y) to highlight."""
    c = Chart(800, 440, theme, title, subtitle, note)
    t = c.t
    x0, y0, w, h = 76, 82, 640, 270
    def px(v): return x0 + v / 100 * w
    def py(v): return y0 + h - v / 100 * h
    for v in range(0, 101, 20):
        c.add(f'<line x1="{px(0)}" y1="{py(v):.1f}" x2="{px(100)}" y2="{py(v):.1f}" stroke="{t["grid"]}"/>')
        c.text(x0 - 10, py(v) + 4, f"{v}%", size=11.5, color=t["muted"], anchor="end")
        c.text(px(v), py(0) + 18, f"{v}%", size=11.5, color=t["muted"], anchor="middle")
    c.add(f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(100)}" y2="{py(0)}" stroke="{t["axis"]}"/>')
    c.add(f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(100)}" y2="{py(100)}" stroke="{t["ref"]}" '
          f'stroke-dasharray="5 5"/>')
    c.text(px(70), py(62), "random order", size=11.5, color=t["muted"])
    c.text(px(50), py(0) + 38, "Share of test cases, highest predicted risk first", size=12,
           color=t["muted"], anchor="middle")
    c.add(f'<text transform="translate({x0 - 50},{py(50)}) rotate(-90)" font-size="12" '
          f'fill="{t["muted"]}" text-anchor="middle">Share of {what} found</text>')
    col = t["series"][0]
    area = "M" + " L".join(f"{px(a):.1f},{py(b):.1f}" for a, b in curve) + f" L{px(100)},{py(0)} L{px(0)},{py(0)} Z"
    c.add(f'<path d="{area}" fill="{col}" fill-opacity="0.08" class="fade" style="animation-delay:1.2s"/>')
    d = "M" + " L".join(f"{px(a):.1f},{py(b):.1f}" for a, b in curve)
    c.add(f'<path d="{d}" pathLength="1" class="draw" fill="none" stroke="{col}" stroke-width="2.5" '
          f'stroke-linejoin="round"/>')
    for j, (mx, my) in enumerate(marks):
        cx, cy = px(mx), py(my)
        delay = 1.6 + 0.3 * j
        c.add(f'<g class="fade" style="animation-delay:{delay:.1f}s">'
              f'<line x1="{cx:.1f}" y1="{py(0)}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="{t["muted"]}" stroke-dasharray="3 4"/>'
              f'<line x1="{px(0)}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="{t["muted"]}" stroke-dasharray="3 4"/>'
              f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{col}" class="pulse"/>'
              f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{col}" stroke="{t["bg"]}" stroke-width="2"/>'
              f'</g>')
        c.text(cx + 12, cy + 18, f"Top {mx:g}% by risk: {fmt(my)}% of {what}", size=12.5,
               weight=600, cls="fade", delay=delay, halo=True)
    return c.svg(label)


def paired_bars(theme, title, subtitle, note, rows, overall, overall_label, legend, label, xmax):
    """rows: (label, value_in, value_out). Horizontal bars, segment vs everyone else."""
    row_h = 40
    top = 104
    h = top + row_h * len(rows) + 58
    c = Chart(800, h, theme, title, subtitle, note)
    t = c.t
    x0, w = 300, 440
    def px(v): return x0 + v / xmax * w
    col_in, col_out = t["series"][0], t["neutral"]
    c.add(f'<rect x="24" y="76" width="14" height="10" rx="2" fill="{col_in}"/>')
    c.text(44, 85, legend[0], size=12.5)
    off = 44 + len(legend[0]) * 7.2 + 24
    c.add(f'<rect x="{off}" y="76" width="14" height="10" rx="2" fill="{col_out}"/>')
    c.text(off + 20, 85, legend[1], size=12.5)
    for v in range(0, int(xmax) + 1, 10):
        c.add(f'<line x1="{px(v):.1f}" y1="{top - 6}" x2="{px(v):.1f}" y2="{top + row_h * len(rows)}" stroke="{t["grid"]}"/>')
        c.text(px(v), top + row_h * len(rows) + 18, f"{v}%", size=11.5, color=t["muted"], anchor="middle")
    ox = px(overall)
    c.add(f'<line x1="{ox:.1f}" y1="{top - 6}" x2="{ox:.1f}" y2="{top + row_h * len(rows)}" '
          f'stroke="{t["text"]}" stroke-dasharray="4 4" class="fade" style="animation-delay:1.1s"/>')
    c.text(ox + 6, top - 10, overall_label, size=11.5, color=t["muted"], cls="fade", delay=1.1)
    for i, (lab, a, b) in enumerate(rows):
        y = top + i * row_h
        c.text(x0 - 14, y + 19, lab, size=12.5, anchor="end")
        delay = 0.08 * i
        c.add(f'<rect x="{x0}" y="{y + 4}" width="{px(a) - x0:.1f}" height="13" rx="3" fill="{col_in}" '
              f'class="growx" style="animation-delay:{delay:.2f}s"/>')
        c.add(f'<rect x="{x0}" y="{y + 19}" width="{px(b) - x0:.1f}" height="13" rx="3" fill="{col_out}" '
              f'class="growx" style="animation-delay:{delay + 0.04:.2f}s"/>')
        c.text(px(a) + 6, y + 15, f"{fmt(a)}%", size=11.5, weight=600, cls="fade", delay=0.9 + delay, halo=True)
        c.text(px(b) + 6, y + 30, f"{fmt(b)}%", size=11.5, color=t["muted"], cls="fade", delay=0.9 + delay, halo=True)
    return c.svg(label)


def diverging_bars(theme, title, subtitle, note, rows, legend, label, vmax=1.0):
    """rows: (label, value). Negative bars to the left of zero, positive to the right."""
    row_h = 30
    top = 108
    h = top + row_h * len(rows) + 64
    c = Chart(800, h, theme, title, subtitle, note)
    t = c.t
    x0, half = 470, 230
    def px(v): return x0 + v / vmax * half
    c.add(f'<rect x="24" y="76" width="14" height="10" rx="2" fill="{t["neg"]}"/>')
    c.text(44, 85, legend[0], size=12.5)
    off = 44 + len(legend[0]) * 7.2 + 24
    c.add(f'<rect x="{off}" y="76" width="14" height="10" rx="2" fill="{t["pos"]}"/>')
    c.text(off + 20, 85, legend[1], size=12.5)
    for k in range(-4, 5):
        v = vmax * k / 4
        c.add(f'<line x1="{px(v):.1f}" y1="{top - 4}" x2="{px(v):.1f}" y2="{top + row_h * len(rows)}" stroke="{t["grid"]}"/>')
        c.text(px(v), top + row_h * len(rows) + 18, signed(v), size=11,
               color=t["muted"], anchor="middle")
    for i, (lab, v) in enumerate(rows):
        y = top + i * row_h
        c.text(x0 - half - 14, y + 18, lab, size=12.5, anchor="end")
        col = t["neg"] if v < 0 else t["pos"]
        x = px(min(v, 0))
        wv = abs(px(v) - x0)
        cls = "growl" if v < 0 else "growx"
        delay = 0.06 * i
        c.add(f'<rect x="{x:.1f}" y="{y + 5}" width="{wv:.1f}" height="16" rx="3" fill="{col}" '
              f'class="{cls}" style="animation-delay:{delay:.2f}s"/>')
        tx = px(v) + (8 if v >= 0 else -8)
        c.text(tx, y + 17.5, signed(v), size=11.5, weight=600, anchor="start" if v >= 0 else "end",
               cls="fade", delay=0.8 + delay)
    c.add(f'<line x1="{x0}" y1="{top - 4}" x2="{x0}" y2="{top + row_h * len(rows)}" stroke="{t["axis"]}" stroke-width="1.5"/>')
    return c.svg(label)


def columns(theme, title, subtitle, note, rows, label, ymax, unit="%", sublabels=None, axis_title=""):
    """rows: (label, value). Vertical columns in one colour."""
    c = Chart(800, 430, theme, title, subtitle, note)
    t = c.t
    x0, y0, w, h = 76, 96, 690, 236
    def py(v): return y0 + h - v / ymax * h
    step = 10 if ymax > 30 else 5
    for v in range(0, int(ymax) + 1, step):
        c.add(f'<line x1="{x0}" y1="{py(v):.1f}" x2="{x0 + w}" y2="{py(v):.1f}" stroke="{t["grid"]}"/>')
        c.text(x0 - 10, py(v) + 4, f"{v}{unit}", size=11.5, color=t["muted"], anchor="end")
    n = len(rows)
    slot = w / n
    bw = min(64, slot * 0.56)
    col = t["series"][0]
    for i, (lab, v) in enumerate(rows):
        cx = x0 + slot * (i + 0.5)
        delay = 0.08 * i
        c.add(f'<rect x="{cx - bw / 2:.1f}" y="{py(v):.1f}" width="{bw:.1f}" height="{py(0) - py(v):.1f}" '
              f'rx="4" fill="{col}" class="growy" style="animation-delay:{delay:.2f}s"/>')
        c.text(cx, py(v) - 8, f"{fmt(v)}{unit}", size=12, weight=600, anchor="middle", cls="fade", delay=0.8 + delay)
        c.text(cx, py(0) + 20, lab, size=12.5, anchor="middle")
        if sublabels:
            c.text(cx, py(0) + 37, sublabels[i], size=11, color=t["muted"], anchor="middle")
    c.add(f'<line x1="{x0}" y1="{py(0)}" x2="{x0 + w}" y2="{py(0)}" stroke="{t["axis"]}"/>')
    if axis_title:
        c.text(x0 + w / 2, py(0) + 58, axis_title, size=12, color=t["muted"], anchor="middle")
    return c.svg(label)


def write_pair(outdir, name, fn, *args, **kwargs):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        (outdir / f"{name}-{theme}.svg").write_text(fn(theme, *args, **kwargs))
