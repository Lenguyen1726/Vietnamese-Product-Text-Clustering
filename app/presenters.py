"""Small, escape-by-default HTML helpers for the local UI."""

from __future__ import annotations

from functools import lru_cache
from html import escape
from pathlib import Path
from urllib.parse import urlencode, urlsplit

PALETTE = (
    ("#b52174", "#fff0f7", "#ed5aa8"),
    ("#ae3c24", "#fff0ec", "#fc735c"),
    ("#935208", "#fff5dd", "#f0a12c"),
    ("#4a42cb", "#efeeff", "#655bf1"),
    ("#096a68", "#e2f8f4", "#0fb8a2"),
    ("#1a61ad", "#e9f4ff", "#439af3"),
)
NAV = (
    ("Khám phá", "/", "compass", "overview"),
    ("Danh mục", "/catalog", "layout-grid", "catalog"),
    ("Tìm tương đồng", "/search", "scan-search", "search"),
    ("Đã lưu", "/saved", "bookmark", "saved"),
    ("Thực nghiệm", "/evaluation", "chart-spline", "evaluation"),
    ("Ranh giới cụm", "/diagnostics", "chart-column-big", "diagnostics"),
    ("Chủ đề cụm", "/captions", "layers", "captions"),
    ("Dữ liệu & EDA", "/quality", "database", "quality"),
    ("Phương pháp", "/methodology", "book-open", "methodology"),
)


@lru_cache(maxsize=40)
def icon(key):
    """Inline icons come exclusively from our bundled Lucide assets."""
    if not key.replace("-", "").isalnum():
        raise ValueError("Biểu tượng không hợp lệ.")
    path = Path(__file__).parent / "static" / "icons" / (key + ".svg")
    return path.read_text(encoding="utf-8").replace("<svg", '<svg aria-hidden="true"')


def device(group):
    choices = (
        ("Máy ảnh", "camera"),
        ("Linh kiện", "cpu"),
        ("Laptop", "laptop"),
        ("Tivi", "headphones"),
        ("Phụ kiện", "mouse"),
        ("Máy tính bảng", "tablet"),
        ("Điện thoại", "smartphone"),
        ("Máy tính để bàn", "monitor"),
    )
    return icon(next((name for start, name in choices if str(group).startswith(start)), "boxes"))


VECTORS = {"tfidf": "TF-IDF", "word2vec": "Word2Vec", "phobert": "PhoBERT"}
ALGORITHMS = {"kmeans": "K-Means", "agglomerative": "Agglomerative", "kmedoids": "K-Medoids"}


def e(value):
    return escape(str(value), quote=True)


def link(path, **params):
    return e(path + ("?" + urlencode(params) if params else ""))


def accent(c):
    a, t, dot = PALETTE[int(c) % len(PALETTE)]
    return f"--accent:{a};--tint:{t};--dot:{dot}"


def cluster_badge(c, name=""):
    text = f"Cụm {c}" + (f" · {name}" if name else "")
    return f'<span class="cluster-id" style="{accent(c)}">{e(text)}</span>'


def source_link(url):
    try:
        parsed = urlsplit(str(url))
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            return f'<a href="{e(url)}" target="_blank" rel="noopener noreferrer">Tin gốc ↗</a>'
    except ValueError:
        pass
    return '<span class="muted">Không có URL</span>'


def layout(title, content, active="", *, model=None):
    model_info = ""
    if model:
        name, k, seed = model
        model_info = (
            f'<a class="model" href="/methodology"><span><i></i>Mô hình cục bộ</span>'
            f"<b>{e(name)}</b><small>K = {k} &nbsp; · &nbsp; Seed {seed}</small></a>"
        )
    chart_script = (
        '<script defer src="/static/charts.js?v=21"></script>' if "data-lines=" in content else ""
    )
    links = []
    for label, href, glyph, key in NAV:
        current = ' aria-current="page"' if active == key else ""
        count = "<span data-total>0</span>" if key == "saved" else ""
        links.append(
            f'<a class="nav-item" href="{href}"{current}>{icon(glyph)}<span>{e(label)}</span>{count}</a>'
        )
    brand = """<a href="/" class="brand" aria-label="VietCluster – Khám phá"><svg viewBox="0 0 42 42" aria-hidden="true">
        <g fill="none" stroke="#c6caff" stroke-width="3"><path d="M9 12L21 34L34 13M9 12L21 7L34 13M21 7V34"/></g>
        <circle cx="9" cy="12" r="6.5" fill="#a5a6ff"/><circle cx="34" cy="13" r="6" fill="#74e0d9"/>
        <circle cx="21" cy="7" r="5" fill="#fff"/><circle cx="21" cy="33" r="7.5" fill="#8786ff"/></svg>VietCluster</a>"""
    return f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)} | VietCluster</title>
<link rel="preload" href="/static/fonts/be-vietnam-pro-vietnamese-500-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="/static/fonts.css"><link rel="stylesheet" href="/static/styles.css?v=21"><link rel="stylesheet" href="/static/analysis.css?v=21">
<script defer src="/static/app.js?v=21"></script>{chart_script}</head>
<body data-page="{e(active)}"><a href="#main" class="skip">Đến nội dung chính</a>
<div class="mobile-head">{brand}<button type="button" class="ghost" aria-controls="sidebar" aria-expanded="false" id="open-nav" aria-label="Mở menu">{icon("menu")}</button></div>
<div class="veil" hidden></div>
<aside id="sidebar">
  <div class="rail-top">{brand}<button type="button" class="ghost" id="close-nav" aria-label="Đóng menu">{icon("x")}</button></div>
  <nav aria-label="Điều hướng chính"><h2>Không gian làm việc</h2>{"".join(links[:4])}
  <h2>Phân tích</h2>{"".join(links[4:-1])}</nav>
  <div class="side-bottom">{model_info}{links[-1]}</div>
</aside>
<main id="main" tabindex="-1"><div class="wrap">{content}</div>
<footer><div class="wrap"><span>VietCluster · Bài đăng Chợ Tốt</span><span>Danh mục Train · Đánh giá trên Dev</span></div></footer></main>
<div id="progress" role="status" hidden>Đang xử lý…</div><div id="toast" role="status" hidden></div></body></html>"""


def bookmark(lid, name):
    return (
        f'<button type="button" class="save ghost" data-save="{e(lid)}" aria-pressed="false" '
        f'aria-label="Lưu bài {e(name)}" title="Lưu bài">{icon("bookmark")}</button>'
    )


def display_name(name):
    return name[:1].upper() + name[1:]


def fmt_number(value):
    return f"{value:,}".replace(",", ".")


def share(n, total):
    return f"{n / total:.1%}".replace(".", ",")


def page_head(title, description="", actions=""):
    description_html = f"<p>{e(description)}</p>" if description else ""
    actions_html = f'<div class="head-actions">{actions}</div>' if actions else ""
    return f'<div class="page-head"><div><h1>{e(title)}</h1>{description_html}</div>{actions_html}</div>'


def metric(label, value, note=""):
    return f'<div class="stat"><div class="label">{e(label)}</div><div class="metric">{e(value)}</div><div class="small">{e(note)}</div></div>'


def panel(title, body, action=""):
    return f'<section class="panel"><div class="panel-title"><h2>{e(title)}</h2>{action}</div>{body}</section>'


def notice(message, ok=False):
    return f'<div class="notice{" ok" if ok else ""}" role="status">{e(message)}</div>'


def empty(title, message, action=""):
    return f'<div class="empty" role="status"><h3>{e(title)}</h3><p>{e(message)}</p>{action}</div>'


def pagination(path, page, pages, params):
    anchor = "#listing" if path == "/cluster" else ""
    if pages <= 1:
        return ""
    parts = []
    if page > 1:
        parts.append(
            f'<a href="{link(path, **params, page=page - 1)}{anchor}" aria-label="Trang trước">‹</a>'
        )
    visible = {1, pages, *range(max(1, page - 2), min(pages, page + 2) + 1)}
    prior = 0
    for p in sorted(visible):
        if prior and p - prior > 1:
            parts.append('<span aria-hidden="true">…</span>')
        if p == page:
            parts.append(f'<span aria-current="page">{p}</span>')
        else:
            parts.append(
                f'<a href="{link(path, **params, page=p)}{anchor}" aria-label="Trang {p}">{p}</a>'
            )
        prior = p
    if page < pages:
        parts.append(
            f'<a href="{link(path, **params, page=page + 1)}{anchor}" aria-label="Trang tiếp">›</a>'
        )
    return '<nav class="pagination" aria-label="Phân trang">' + "".join(parts) + "</nav>"


def option(value, label, selected):
    return f'<option value="{e(value)}"{" selected" if str(value) == str(selected) else ""}>{e(label)}</option>'


def bars(items, *, maximum=None):
    """CSS bar chart and explicit values; does not hide negative values."""
    items = list(items)
    max_value = (
        max((abs(float(item[1])) for item in items), default=1) if maximum is None else maximum
    )
    max_value = max(float(max_value), 1e-12)
    rows = []
    for label, value, color, formatted in items:
        width = max(0.0, min(100.0, 100 * float(value) / max_value))
        rows.append(
            f'<div class="bar-row"><span>{e(label)}</span><div class="track" aria-hidden="true"><div class="bar" style="--accent:{color};width:{width:.4f}%"></div></div><span class="bar-number">{e(formatted)}</span></div>'
        )
    return '<div class="bars">' + "".join(rows) + "</div>"


def table(headers, rows, *, label="Bảng kết quả"):
    return (
        '<div class="tablewrap" tabindex="0" role="region" aria-label="'
        + e(label)
        + '"><table><thead><tr>'
        + "".join(f'<th scope="col">{e(h)}</th>' for h in headers)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def trow(values, best=False):
    cell_class = ' class="best"' if best else ""
    cells = "".join(f"<td{cell_class}>{e(v)}</td>" for v in values)
    return "<tr>" + cells + "</tr>"
