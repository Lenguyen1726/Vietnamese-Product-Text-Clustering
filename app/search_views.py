"""Query forms and result presentation. Ranking remains in RetrievalIndex."""

from time import perf_counter

from app.catalog_data import normalize_search
from app.presenters import (
    cluster_badge,
    e,
    icon,
    link,
    notice,
    option,
    page_head,
    panel,
)
from app.rankings import compare_rankings


def search(self, lid="", text="", mode="compare", searched=False, title=""):
    if mode not in {"global", "cluster", "compare"}:
        raise ValueError("Phạm vi không hợp lệ.")
    text = " ".join(x for x in (title, text) if x.strip())
    flags = lambda active: "" if active else " hidden"
    selected = bool(lid)
    modes = (
        option("compare", "So sánh cả hai", mode)
        + option("global", "Toàn danh mục", mode)
        + option("cluster", "Trong cùng cụm", mode)
    )
    form = f"""<section class="panel query">
      <div class="subtabs" role="group" aria-label="Cách tìm">
        <button type="button" data-search-tab="text" aria-pressed="{str(not selected).lower()}">{icon("file-text")}Nhập mô tả</button>
        <button type="button" data-search-tab="id" aria-pressed="{str(selected).lower()}">{icon("package")}Chọn bài đăng</button>
      </div>
      <form action="/search" autocomplete="off">
        <div data-field="text"{flags(not selected)}>
         <label class="sr" for="text">Tiêu đề hoặc mô tả</label>
         <textarea id="text" name="text" maxlength="2000" rows="3" required{" disabled" if selected else ""}
         placeholder="Nhập tên hoặc mô tả sản phẩm, ví dụ laptop Dell Core i5 RAM 8GB…">{e(text)}</textarea>
        </div>
        <div class="pick" data-field="id"{flags(selected)}>
          <label for="id">Tên hoặc mã bài trong danh mục Train</label>
          <input id="id" name="id" value="{e(lid)}" maxlength="100" placeholder="Gõ tên rồi chọn gợi ý, hoặc nhập mã bài" required{" disabled" if not selected else ""}
            data-suggest aria-controls="picks" aria-autocomplete="list" aria-expanded="false" role="combobox">
          <ul id="picks" role="listbox" hidden></ul>
        </div>
        <div class="query-actions"><label for="mode">Phạm vi</label><select id="mode" name="mode">{modes}</select>
        <button name="go" value="1">{icon("scan-search")}Tìm Top 5</button></div>
      </form>
    </section>"""
    if searched or lid or text:
        result = _search_result(self, lid, text, mode)
        if 'class="result"' in result:
            form = (
                '<details class="adjust"><summary>'
                + icon("sliders-horizontal")
                + " Đổi truy vấn hoặc phạm vi</summary>"
                + form
                + "</details>"
            )
    else:
        demos = [
            ("ct136340760", "iPhone 15 Pro Max"),
            ("ct136289092", "Sạc laptop Asus"),
            ("ct136299084", "Magic Mouse"),
        ]
        quick = "".join(
            f'<a href="{link("/search", id=d, mode="compare")}">{e(label)} {icon("arrow-up-right")}</a>'
            for d, label in demos
            if self.catalog.is_catalog_id(d)
            and normalize_search(label)
            in normalize_search(self.index.names[self.index.id_to_idx[d]])
        )
        if quick:
            form += '<div class="demos"><b>So sánh nhanh</b>' + quick + "</div>"
        examples = self.reps[self.reps["rank"] == 1].sort_values("cluster_id")
        cards = "".join(self.product(self.index.id_to_idx[lid]) for lid in examples.listing_id)
        result = (
            '<div class="panel-title"><h2>Thử với bài đăng đại diện</h2><a href="/catalog">Mở danh mục →</a></div><div class="product-grid">'
            + cards
            + "</div>"
        )
    return self.layout(
        "Tìm tương đồng",
        page_head(
            "Tìm sản phẩm tương đồng",
            "Xếp hạng theo cosine similarity trên Train, loại chính bài truy vấn và các biến thể gần trùng.",
        )
        + form
        + result,
        "search",
    )


def _search_result(self, lid, text, mode):
    i = self.index
    try:
        if bool(lid) == bool(text.strip()):
            raise ValueError("Hãy chọn một bài có sẵn hoặc nhập một mô tả để tìm sản phẩm.")
        if lid and not self.catalog.is_catalog_id(lid):
            raise ValueError("Sản phẩm không thuộc danh mục Train. Chọn lại từ danh mục.")
        modes = ["global", "cluster"] if mode == "compare" else [mode]
        responses = []
        for method in modes:
            t = perf_counter()
            response = i.search(method, query_id=lid or None, query_text=text if not lid else None)
            responses.append((response, (perf_counter() - t) * 1000))
        error = next(
            (r.message for r, _ in responses if r.status not in {"ok", "fewer_than_k"}), None
        )
        if error is not None:
            return (
                notice(error or "Không thể xử lý truy vấn.")
                + '<a class="button secondary" href="/catalog">Chọn một sản phẩm có sẵn</a>'
            )
        c = responses[0][0].query_cluster
        if c is None:
            return notice("Truy vấn chưa xác định được cụm.")
        qname = str(i.names[i.id_to_idx[lid]]) if lid else str(text)
        direct = (
            f'<a class="original" href="{link("/product", id=lid)}">Xem bài {e(lid)} ↗</a>'
            if lid
            else ""
        )
        context = (
            f'<div class="query-panel"><div class="eyebrow">Truy vấn hiện tại {direct}</div><h2>{e(qname)}</h2>'
            f'{cluster_badge(c, self.name(c))} <span class="badge badge-neutral">{e(self.model_label)}</span></div>'
        )
        shared_ids = (
            set(responses[0][0].results.listing_id) & set(responses[1][0].results.listing_id)
            if len(responses) == 2
            else set()
        )
        results = []
        for response, latency in responses:
            label = "Toàn danh mục Train" if response.method == "global" else "Trong cùng cụm Train"
            products = "".join(
                self.product(
                    i.id_to_idx[r.listing_id],
                    r.cosine_similarity,
                    rank=int(r.rank),
                    shared=r.listing_id in shared_ids,
                )
                for r in response.results.itertuples()
            )
            results.append(
                panel(
                    label,
                    f'<p class="muted">{len(response.results)}/5 kết quả · {response.n_excluded_duplicates} biến thể đã loại khi duyệt · {latency:.1f} ms (truy vấn hiện tại)</p>'
                    + (notice(response.message) if response.message else "")
                    + f'<div class="product-list">{products}</div>',
                )
            )
        if len(responses) == 2:
            ranking = compare_rankings(responses)
            if ranking:
                context += ranking
            return context + '<div class="split matches">' + "".join(results) + "</div>"
        return context + results[0]
    except ValueError as exc:
        return notice(str(exc)) + '<a class="button secondary" href="/catalog">Chọn từ danh mục</a>'
    except (ImportError, FileNotFoundError, OSError) as exc:
        return (
            notice(str(exc))
            + '<p class="muted">Nếu truy vấn văn bản chưa dùng được, kiểm tra PyVi/Gensim trong môi trường Python hoặc chọn mã có sẵn.</p><a class="button secondary" href="/catalog">Về danh mục</a>'
        )
