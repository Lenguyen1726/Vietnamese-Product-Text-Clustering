"""Join two Top 5 lists by listing ID, keeping the original scores and ranks."""

from app.presenters import bookmark, e, icon, link, source_link


def compare_rankings(responses):
    (global_response, _), (cluster_response, _) = responses
    left = {r.listing_id: r for r in global_response.results.itertuples()}
    right = {r.listing_id: r for r in cluster_response.results.itertuples()}
    common = left.keys() & right.keys()
    rows = []
    for lid in dict.fromkeys([*left, *right]):
        record = left.get(lid) or right[lid]
        a = str(left[lid].rank) if lid in left else "—"
        b = str(right[lid].rank) if lid in right else "—"
        status = "both" if lid in common else "single"
        rows.append(f"""<div class="rank-row {status}">
            <div><a href="{link("/product", id=lid)}">{e(record.product_name)}</a>
            <small>Cụm {int(record.cluster_id)} · {e(lid)} · {source_link(record.url)}</small></div>
            <span><em>Cosine</em>{record.cosine_similarity:.4f}</span>
            <b><em>Toàn bộ</em>{a}</b><b><em>Trong cụm</em>{b}</b>
            {bookmark(lid, record.product_name)}</div>""")
    if not rows:
        return ""
    overlap = (
        f"{len(common)}/5 bài trùng nhau"
        if len(left) == len(right) == 5
        else f"{len(common)} bài trùng nhau"
    )
    switch = (
        f'<button type="button" class="secondary" aria-pressed="false" data-only-unique>{icon("filter")}Chỉ xem bài khác nhau</button>'
        if len(common) and left.keys() != right.keys()
        else ""
    )
    return f"""<section class="panel ranking"><div class="panel-title">
        <h2>Đối chiếu thứ hạng <span>{overlap}</span></h2>{switch}</div>
        <div class="rank-row heading"><strong>Sản phẩm</strong><span>Cosine</span><b>Toàn bộ</b><b>Trong cụm</b><span>Lưu</span></div>
        {"".join(rows)}
        <p class="hint">Dấu “—” nghĩa là bài không có trong Top 5 của phạm vi đó.</p></section>"""
