"""Train-only caption provenance and topic gallery."""

from __future__ import annotations

import pandas as pd

from app.dashboard import cloud, keys
from app.dev_data import APP_DATA
from app.presenters import (
    accent,
    cluster_badge,
    display_name,
    e,
    icon,
    link,
    notice,
    page_head,
    panel,
    table,
)


def read_titles(index, path=APP_DATA / "captions_title.csv"):
    if not path.exists():
        return None
    frame = pd.read_csv(path, keep_default_na=False).set_index("cluster_id", verify_integrity=True)
    if set(frame.index) != set(range(index.k)) or not frame.run_id.eq(index.run_id).all():
        raise ValueError("Bảng caption tiêu đề không khớp mô hình.")
    for c, row in frame.iterrows():
        if row.needs_review:
            continue
        examples = set(row.example_ids.split("|"))
        if (
            len(examples) < 2
            or not 2 <= len(row.caption.split()) <= 5
            or min(row.title_count, row.support_count) < 2
        ):
            raise ValueError("Caption thiếu bằng chứng.")
        if any(
            uid not in index.id_to_idx or index.labels[index.id_to_idx[uid]] != c
            for uid in examples
        ):
            raise ValueError("Mã bài minh họa sai cụm Train.")
    return frame


def title_row(view, c):
    if view.titles is not None and not view.titles.loc[c, "needs_review"]:
        return view.titles.loc[c]
    return None


def base_note(view, c):
    cap = view.captions.loc[c]
    total = view.catalog.cluster_counts[c]
    if cap.needs_review:
        key = view.keywords.loc[view.keywords.cluster_id.eq(c)].sort_values("rank")
        if key.empty:
            return "Thiếu từ khóa dự phòng."
        return (
            f"{int(cap.support_count)}/{total} bài chứa từ khóa dự phòng “{key.keyword.iloc[0]}”."
        )
    return f"{int(cap.support_count)}/{total} bài chứa cụm từ này."


def topic_evidence(view, c):
    base = view.captions.loc[c]
    row = title_row(view, c)
    original = f'<p class="hint">Caption gốc · {e(base.caption)}. {e(base_note(view, c))}</p>'
    if row is None:
        return panel("Căn cứ đặt tên", original)
    links = "".join(
        f'<a href="{link("/product", id=lid)}">{e(lid)} {icon("arrow-up-right")}</a>'
        for lid in row.example_ids.split("|")
    )
    title = (
        f"{int(row.title_count)} tiêu đề chứa “{e(row.caption)}” · c-TF-IDF {row.title_weight:.6f}"
    )
    return panel(
        "Căn cứ đặt tên", f'<p>{title}</p><div class="title-links">{links}</div>' + original
    )


def captions_view(view):
    rows, tiles = [], []
    for c in range(view.index.k):
        total = view.catalog.cluster_counts[c]
        base = view.captions.loc[c]
        row = title_row(view, c)
        label = display_name(view.name(c))
        support = (
            f"{int(row.title_count)}/{total} tiêu đề · {row.title_count / total:.1%}"
            if row is not None
            else "Dùng tên gốc"
        )
        weight = f"{row.title_weight:.6f}" if row is not None else "—"
        rows.append(f"""<tr><td><a href="/cluster?c={c}">{cluster_badge(c)}</a></td>
            <td>{e(label)}</td><td>{e(support)}</td><td>{weight}</td>
            <td>{e(base.caption)}<br><small>{e(base_note(view, c))}</small></td></tr>""")
        tiles.append(f'''<article class="panel tile" style="{accent(c)}"><div class="panel-title">
            <h2><a href="/cluster?c={c}">{e(label)}</a></h2>{cluster_badge(c)}</div>
            <p class="tile-proof">{e(support)}</p>{cloud(view, c)}
            <div class="keys">{keys(view, c)}</div><a href="/cluster?c={c}">Xem {total} bài và căn cứ đặt tên →</a></article>''')
    fallback = sum(title_row(view, c) is None for c in range(view.index.k))
    repeated = view.index.k - len({view.name(c).casefold() for c in range(view.index.k)})
    tools = '<a href="/download?f=keywords" class="button secondary">Từ khóa CSV</a>'
    if view.titles is not None:
        tools += '<a href="/download?f=title-captions" class="button">Caption CSV</a>'
    return view.layout(
        "Chủ đề cụm",
        page_head(
            "Chủ đề cụm sản phẩm",
            "Caption gợi ý lấy từ tiêu đề Train. WordCloud mô tả toàn bộ văn bản đã làm sạch của từng cụm Train.",
            tools,
        )
        + '<div class="gallery">'
        + "".join(tiles)
        + "</div>"
        + panel(
            "Đối chiếu caption",
            f'<p class="muted">Trùng tên · {repeated} &nbsp; Dùng lại tên gốc · {fallback} &nbsp; Tên dự phòng trong bản gốc · {int(view.captions.needs_review.sum())}</p>'
            + table(
                [
                    "Cụm",
                    "Caption gợi ý",
                    "Tiêu đề chứa cụm từ",
                    "c-TF-IDF tiêu đề",
                    "Caption gốc và bằng chứng",
                ],
                rows,
            ),
            '<a href="/download?f=captions">CSV gốc</a>',
        )
        + notice(
            "Một cụm có thể chứa nhiều dòng sản phẩm. Cụm từ được xếp hạng bằng c-TF-IDF trên tiêu đề, dài 2–5 từ và có mặt trong ít nhất 2 bài Train khác mã. Tỷ lệ xuất hiện không đo độ chính xác hay độ thuần nhất của cụm."
        ),
        "captions",
    )
