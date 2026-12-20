"""Interactive exploration of per-point Dev cosine distances."""

from __future__ import annotations

from math import ceil

from app.dashboard import cloud
from app.dev_data import CODES, K_RANGE
from app.presenters import (
    ALGORITHMS,
    VECTORS,
    e,
    empty,
    icon,
    link,
    notice,
    option,
    page_head,
    pagination,
    source_link,
)

PAGE_SIZE = 7
SORTS = {
    "near": "Gần 0 nhất · cả hai phía",
    "negative": "Silhouette âm · thấp nhất trước",
    "positive": "Không âm · gần 0 trước",
}


def _controls(grid, code, k, sort, q):
    choices = []
    for tag in CODES:
        r = grid.loc[(tag, k)]
        label = f"{tag} · {VECTORS[r.vectorization]} + {ALGORITHMS[r.algorithm]}"
        choices.append(option(tag, label, code))
    ks = "".join(option(n, f"K = {n}", k) for n in K_RANGE)
    modes = "".join(option(v, name, sort) for v, name in SORTS.items())
    return f'''<form action="/diagnostics" class="boundary-controls panel">
        <label>Tổ hợp<select name="experiment">{"".join(choices)}</select></label>
        <label>Số cụm<select name="k">{ks}</select></label>
        <label>Thứ tự xem<select name="sort">{modes}</select></label>
        <label>Tìm bài Dev<input name="q" value="{e(q)}" maxlength="160" placeholder="Tên hoặc mã bài"></label>
        <button>{icon("filter")} Lọc</button></form>'''


def _cluster(view, run, point, other):
    c = int(point.nearest_other_cluster if other else point.cluster_id)
    value = point.b_i if other else point.a_i
    role = "Cụm khác gần nhất" if other else "Cụm được gán"
    formula = "b(i)" if other else "a(i)"
    terms = view.dev.terms.loc[(run, c)]
    keywords = "".join(f"<span>{e(word)}</span>" for word in terms)
    deployed = run == view.index.run_id
    name = f"Cụm {c}"
    if deployed:
        name += " · " + view.name(c)
    extra = cloud(view, c) if deployed else ""
    return f"""<div class="pair-box {"adjacent" if other else "assigned"}">
        <span>{role}</span><h3>{e(name)}</h3>
        <strong>{formula} = {value:.6f}</strong>
        <div class="pair-terms">{keywords}</div>{extra}</div>"""


def _article(view, run, lid, point):
    entry = view.dev.listings.loc[lid]
    s = point.silhouette
    interpretation = (
        "Khoảng cách trung bình đến cụm khác nhỏ hơn khoảng cách trong cụm."
        if s < 0
        else "Bài gần cụm được gán hơn theo khoảng cách trung bình."
        if s > 0
        else "Hai khoảng cách trung bình bằng nhau."
    )
    raw = entry.description.strip() or "Bài đăng không có mô tả."
    return f"""<article class="panel inspect" id="inspect">
      <div class="inspect-meta"><span>Dev · {e(lid)}</span>{source_link(entry.url)}</div>
      <h2>{e(entry.product_name)}</h2>
      <details class="description" open><summary>Mô tả gốc</summary><p tabindex="0">{e(raw)}</p></details>
      <div class="pair-summary"><strong>s(i) = {s:+.6f}</strong>
      <span>{interpretation}</span></div>
      <div class="pair">{_cluster(view, run, point, False)}{_cluster(view, run, point, True)}</div>
      <p class="hint">a(i) là khoảng cách cosine trung bình tới các bài khác trong cụm được gán. b(i) là giá trị trung bình nhỏ nhất khi so với từng cụm khác. Tính trên Dev. Từ khóa lấy từ Train của đúng tổ hợp và K.
      {"WordCloud mô tả toàn cụm Train." if run == view.index.run_id else "WordCloud của mô hình triển khai chỉ hiển thị ở T3, K = " + str(view.index.k) + "."}</p>
      </article>"""


def diagnostics(view, experiment="", k=None, sort="near", q="", page=1, lid=""):
    code = experiment or view.cfg["global_candidate"]["experiment_id"]
    k = view.index.k if k is None else k
    if code not in CODES or k not in K_RANGE or sort not in SORTS:
        raise ValueError("Tham số phân tích không hợp lệ.")
    data = view.dev
    r = data.grid.loc[(code, k)]
    back = (
        f'<a class="button secondary" href="{link("/evaluation", k=k)}#negative">Về biểu đồ cột</a>'
    )
    head = page_head(
        "Ranh giới giữa hai cụm",
        f"{code} · {VECTORS[r.vectorization]} + {ALGORITHMS[r.algorithm]} · K = {k} · Dev · seed 0",
        back,
    )
    if not data.ready:
        return view.layout(
            "Ranh giới cụm",
            head + notice("Thiếu bảng chi tiết. Chạy python scripts/build_app_data.py."),
            "diagnostics",
        )
    controls = _controls(data.grid, code, k, sort, q)
    all_rows = data.runs[r.run_id]
    singletons = int(all_rows.a_i.isna().sum())
    n = len(all_rows)
    negative = int(r.n_negative_silhouette)
    note = f"Tạm ẩn {singletons} bài thuộc cụm đơn vì s(i) = 0 theo quy ước." if singletons else ""
    percent = f"{negative / n:.2%}".replace(".", ",")
    intro = f"""<div class="inspect-note"><b>{negative}/{n} bài có Silhouette âm ({percent})</b>
        <span>Điểm càng gần 0, hai khoảng cách trung bình càng gần nhau theo tỷ lệ.
        Điểm âm không đủ để kết luận gán sai. {note}</span></div>"""
    rows = data.cases(code, k, sort, q)
    params = {"experiment": code, "k": k, "sort": sort, "q": q}
    pages = max(1, ceil(len(rows) / PAGE_SIZE))
    page = min(max(1, page), pages)
    subset = rows.iloc[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]
    if lid and lid not in subset.index:
        raise ValueError("Mã bài nằm ngoài danh sách Dev đang xem.")
    content = head + controls + intro
    if subset.empty:
        content += empty(
            "Không có bài phù hợp",
            "Đổi bộ lọc hoặc xem cả hai phía của ranh giới.",
            f'<a href="{link("/diagnostics", experiment=code, k=k)}">Xóa lọc</a>',
        )
    else:
        selected = lid or subset.index[0]
        links = []
        for uid, row in subset.iterrows():
            name = data.listings.at[uid, "product_name"]
            url = link("/diagnostics", **params, page=page, id=uid)
            links.append(f'''<a href="{url}#inspect" class="case-item" aria-current="{str(uid == selected).lower()}">
                 <span>{e(name)}<small>{e(uid)} · Cụm {int(row.cluster_id)} → {int(row.nearest_other_cluster)}</small></span>
                 <b class="{"below" if row.silhouette < 0 else "above"}">{row.silhouette:+.5f}</b></a>''')
        cases = f"""<section class="panel cases"><div class="panel-title"><h2>Bài đăng ({len(rows)})</h2><span>s(i)</span></div>
            {"".join(links)}{pagination("/diagnostics", page, pages, params)}</section>"""
        content += (
            '<div class="case-grid">'
            + cases
            + _article(view, r.run_id, selected, subset.loc[selected])
            + "</div>"
        )
    return view.layout("Ranh giới cụm", content, "diagnostics")
