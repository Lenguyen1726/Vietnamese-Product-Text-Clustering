"""Browse the saved Train topics. Dot positions encode no learned distances."""

from __future__ import annotations

from app.explore import line_chart
from app.presenters import (
    accent,
    device,
    display_name,
    e,
    fmt_number,
    icon,
    link,
    share,
)


def cloud(view, c):
    path = view.topics_dir / "wordclouds" / f"cluster_{c}_wordcloud.png"
    if not path.is_file():
        return (
            '<p class="missing">WordCloud chưa có. Bạn vẫn có thể xem từ khóa và bài đại diện.</p>'
        )
    return (
        f'<a href="/wordcloud?c={c}" class="cloud-open" title="Phóng to WordCloud">'
        f'<img loading="lazy" class="cloud" src="/wordcloud?c={c}" alt="WordCloud c-TF-IDF của cụm {c}">'
        f"{icon('maximize-2')}</a>"
    )


def keys(view, c, limit=5):
    ranked = view.keywords[view.keywords.cluster_id == c].sort_values("rank").head(limit)
    return "".join(
        f'<span title="c-TF-IDF {r.weight:.5f}">{e(r.keyword.replace("_", " "))}</span>'
        for r in ranked.itertuples()
    )


def preview(view, c, initial):
    index = view.index
    name = display_name(view.name(c))
    count = view.catalog.cluster_counts[c]
    reps = view.reps[view.reps.cluster_id == c].sort_values("rank")
    links = []
    for r in reps.itertuples():
        row = index.id_to_idx[r.listing_id]
        links.append(
            f'<a class="rep" href="{link("/product", id=r.listing_id)}" title="{e(index.names[row])}">'
            f"<i>{device(index.groups[row])}</i><span>{e(index.names[row])}</span>{icon('chevron-right')}</a>"
        )
    review = '<small class="review">Cần rà soát</small>' if view.needs_review(c) else ""
    return f"""<section data-detail="{c}" style="{accent(c)}"{"" if c == initial else " hidden"}>
      <div class="topic-head"><span class="c-label"><i></i>Cụm {c}</span>{review}
      <span class="volume">{count} bài · {share(count, len(view.catalog_rows))}</span></div>
      <h2 title="Cụm từ nổi bật từ Train, xem chi tiết để kiểm tra mức độ bao phủ">{e(name)}</h2>
      <p class="title-support">{e(view.title_support(c))}</p>
      <div class="keys" aria-label="Từ khóa nổi bật">{keys(view, c)}</div>
      <div class="subtabs" role="group" aria-label="Nội dung cụm">
      <button type="button" data-tab="reps" aria-pressed="true">Bài đại diện</button>
      <button type="button" data-tab="cloud" aria-pressed="false">WordCloud</button></div>
      <div class="examples">{"".join(links)}</div><div class="word-preview" hidden>{cloud(view, c)}</div>
      <a class="button detail-action" href="/cluster?c={c}">Xem chi tiết cụm {icon("arrow-right")}</a></section>"""


def overview(view):
    counts = view.catalog.cluster_counts
    initial, largest = counts.most_common(1)[0]
    n = len(view.catalog_rows)
    labels, details, sizes = [], [], []
    for c, count in counts.most_common():
        label = display_name(view.name(c))
        labels.append(
            f'<a href="/cluster?c={c}" class="cluster" data-c="{c}" data-n="{count}" '
            f'style="{accent(c)}" aria-label="Cụm {c}, {e(label)}, {count} bài">'
            f"<i></i><b>{e(label)}</b><small>Cụm {c}</small><span>{count}</span></a>"
        )
        details.append(preview(view, c, initial))
        sizes.append(
            f'<a href="/cluster?c={c}" class="size" style="{accent(c)}">'
            f"<span><i></i>{e(label)}</span><b>{count}</b><small>{share(count, n)}</small>"
            f'<em><i style="width:{100 * count / largest:.3f}%"></i></em></a>'
        )
    title = f"""<div class="page-head discovery"><div><h1>Khám phá sản phẩm</h1>
       <p>{fmt_number(n)} bài đăng · {len(counts)} cụm chủ đề · Chợ Tốt</p></div>
       <form class="quick" action="/catalog" autocomplete="off">
       <label class="sr" for="quick-q">Tìm sản phẩm trong danh mục</label>{icon("search")}
       <input type="search" id="quick-q" name="q" placeholder="Tìm tên sản phẩm hoặc mã bài…" maxlength="200"
         data-suggest aria-controls="suggestions" aria-autocomplete="list" aria-expanded="false" role="combobox">
       <kbd>/</kbd><ul id="suggestions" role="listbox" hidden></ul></form></div>"""
    body = f"""<section class="workspace panel"><div class="map-area">
      <div class="panel-title"><h2>Bản đồ cụm</h2>
      <div class="map-buttons"><div class="switch" role="group" aria-label="Kiểu hiển thị">
        <button type="button" data-mode="map" aria-label="Sơ đồ" aria-pressed="true">{icon("chart-scatter")}<span>Sơ đồ</span></button>
        <button type="button" data-mode="list" aria-label="Danh sách" aria-pressed="false">{icon("list")}<span>Danh sách</span></button>
      </div><button type="button" class="ghost" data-expand aria-label="Phóng to sơ đồ" aria-pressed="false">
      {icon("maximize-2")}{icon("minimize-2")}</button></div></div>
      <div class="islands"><canvas aria-hidden="true"></canvas>{"".join(labels)}</div>
      <noscript><a href="/captions">Mở danh sách cụm và WordCloud</a></noscript><div class="map-note">{icon("info")}<span>Mỗi chấm là một bài đăng. Vị trí chỉ để minh họa quy mô cụm.</span></div>
      </div><div class="focus-panel" aria-live="polite">{"".join(details)}</div></section>
      <div class="dashboard">{line_chart(view, view.cfg["global_candidate"]["experiment_id"], compact=True)}
      <section class="panel sizes"><div class="panel-title"><h2>Quy mô từng cụm</h2>
      <a class="ghost" href="/download?f=cluster-sizes" aria-label="Tải CSV quy mô cụm" title="Tải CSV">{icon("download")}</a></div>
      <p class="muted">Tỷ trọng trong {fmt_number(n)} bài Train</p>{"".join(sizes)}</section></div>
      <script defer src="/static/map.js?v=2"></script>"""
    return view.layout("Khám phá", title + body, "overview")
