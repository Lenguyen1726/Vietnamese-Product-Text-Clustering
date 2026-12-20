"""Server-rendered Vietnamese catalog and NLP research views."""

from __future__ import annotations

import json
import random
from functools import partial
from pathlib import Path

import pandas as pd

from app.boundaries import diagnostics as render_diagnostics
from app.catalog_data import CatalogData
from app.dashboard import cloud, overview
from app.dev_data import DevData
from app.explore import dev_series
from app.frozen_index import TOPICS
from app.presenters import (
    ALGORITHMS,
    PALETTE,
    VECTORS,
    accent,
    bars,
    bookmark,
    cluster_badge,
    device,
    display_name,
    e,
    empty,
    fmt_number,
    icon,
    layout,
    link,
    metric,
    notice,
    option,
    page_head,
    pagination,
    panel,
    source_link,
)
from app.reports import ReportViews
from app.search_views import search as render_search
from app.topic_report import captions_view as render_captions
from app.topic_report import read_titles, title_row, topic_evidence


class CatalogViews(ReportViews):
    """Connect Train browsing and independent Dev reports to the local server."""

    def __init__(self, index, topics_dir: Path, evaluation_dir: Path):
        self.index = index
        self.layout = partial(layout, model=(self.model_label, index.k, index.seed))
        self.topics_dir, self.evaluation_dir = Path(topics_dir), Path(evaluation_dir)
        self.catalog = CatalogData(index)
        self.catalog_rows = self.catalog.rows
        self.captions = pd.read_csv(self.topics_dir / "captions.csv").set_index(
            "cluster_id", verify_integrity=True
        )
        self.keywords = pd.read_csv(self.topics_dir / "keywords.csv")
        self.reps = pd.read_csv(self.topics_dir / "representatives.csv", dtype={"listing_id": str})
        self.cfg = json.loads(
            (self.evaluation_dir / "selected_configuration.json").read_text(encoding="utf-8")
        )
        self.comparison = pd.read_csv(
            self.evaluation_dir / "best_configuration_by_algorithm_vectorization.csv"
        )
        self.experiments = pd.read_csv(self.evaluation_dir / "experiment_comparison.csv")
        if not self.comparison.split.eq("dev").all() or not self.experiments.split.eq("dev").all():
            raise ValueError("Ứng dụng chỉ đọc kết quả Dev.")
        self.series = dev_series(self.experiments)
        self.dev = DevData(self.evaluation_dir)
        self.titles = read_titles(index) if self.topics_dir.resolve() == TOPICS.resolve() else None
        self.review = {}
        review_path = self.topics_dir / "caption_review.csv"
        if review_path.exists():
            self.review = pd.read_csv(review_path).set_index("cluster_id")["review_note"].to_dict()
        if set(self.captions.index) != set(range(index.k)):
            raise ValueError("Thiếu caption của cụm.")
        if not all(self.catalog.is_catalog_id(lid) for lid in self.reps.listing_id):
            raise ValueError("Sản phẩm đại diện ngoài Train.")
        if any(
            int(index.labels[index.id_to_idx[r.listing_id]]) != int(r.cluster_id)
            for r in self.reps.itertuples()
        ):
            raise ValueError("Sản phẩm đại diện khác cụm đã lưu.")

    def name(self, c):
        row = title_row(self, c)
        return str(row.caption if row is not None else self.captions.loc[c, "caption"])

    def title_support(self, c):
        row = title_row(self, c)
        if row is None:
            return "Caption gốc từ văn bản Train"
        return (
            f"Cụm từ nổi bật trong {int(row.title_count)}/{self.catalog.cluster_counts[c]} tiêu đề"
        )

    def needs_review(self, c):
        return title_row(self, c) is None and bool(self.captions.loc[c, "needs_review"])

    @property
    def model_label(self):
        i = self.index
        return f"{VECTORS.get(i.vectorization, i.vectorization)} + {ALGORITHMS.get(i.algorithm, i.algorithm)}"

    def overview(self):
        return overview(self)

    def suggest(self, query):
        found = self.catalog.find(query, page_size=6)
        return [
            {
                "id": str(self.index.ids[r]),
                "name": str(self.index.names[r]),
                "cluster": int(self.index.labels[r]),
            }
            for r in found.rows
        ]

    def saved(self, ids=""):
        selected = list(
            dict.fromkeys(lid for lid in ids.split(",") if self.catalog.is_catalog_id(lid))
        )[:100]
        cards = "".join(self.product(self.index.id_to_idx[lid]) for lid in selected)
        no_items = empty(
            "Bạn chưa lưu bài nào",
            "Nhấn biểu tượng dấu trang ở một sản phẩm để xem lại tại đây.",
            '<a class="button" href="/catalog">Duyệt danh mục</a>',
        )
        return self.layout(
            "Đã lưu",
            page_head(
                "Bài đăng đã lưu", "Danh sách riêng trên trình duyệt này. Lưu tối đa 100 bài."
            )
            + f'<div class="product-grid" data-saved-list>{cards}</div>'
            + ("<div data-no-items hidden>" if selected else "<div data-no-items>")
            + no_items
            + "</div>",
            "saved",
        )

    def product(self, row, score=None, show_description=False, rank=None, shared=False):
        i = self.index
        if not i.catalog_mask[row]:
            raise ValueError("Sản phẩm không thuộc Train.")
        lid, c = str(i.ids[row]), int(i.labels[row])
        s = f'<span class="score">Cosine {score:.3f}</span>' if score is not None else ""
        r = f'<b class="rank">#{rank}</b>' if rank is not None else ""
        desc = (
            f'<p class="snippet">{e(str(i.info.iloc[row].clean_text)[:250])}</p>'
            if show_description
            else ""
        )
        common = '<span class="common">Cả hai</span>' if shared else ""
        return (
            f'<article class="result"><div class="result-head" style="{accent(c)}">'
            f'<i class="device">{device(i.groups[row])}</i>{r}'
            f'<a href="/cluster?c={c}">{cluster_badge(c)}</a>{s}{common}{bookmark(lid, i.names[row])}</div>'
            f'<h3><a href="{link("/product", id=lid)}">{e(i.names[row])}</a></h3>'
            f'<p class="meta">{e(i.groups[row])} · {e(lid)}</p>{desc}'
            f'<div class="product-actions"><a href="{link("/search", id=lid, mode="compare")}">{icon("scan-search")} Tìm tương đồng</a>'
            f"{source_link(i.urls[row])}</div></article>"
        )

    def catalog_page(self, q="", cluster="", category="", sort="name", page=1):
        found = self.catalog.find(q, cluster, category, sort, page)
        cl_opts = option("", "Tất cả cụm", cluster) + "".join(
            option(c, f"Cụm {c} · {self.name(c)}", cluster) for c in range(self.index.k)
        )
        cat_opts = option("", "Tất cả danh mục", category) + "".join(
            option(c, c, category) for c in self.catalog.categories
        )
        form = f"""<form action="/catalog" class="form-grid panel">
            <div><label for="q">Tên hoặc mã bài</label><input type="search" id="q" name="q" value="{e(q)}" maxlength="200" placeholder="VD. laptop Dell"></div>
            <div><label for="cluster">Cụm sản phẩm</label><select name="cluster" id="cluster">{cl_opts}</select></div>
            <div><label for="category">Danh mục nguồn</label><select name="category" id="category">{cat_opts}</select></div>
            <div><label for="sort">Sắp xếp</label><select id="sort" name="sort">{option("name", "Tên A–Z", sort)}{option("cluster", "Theo cụm", sort)}</select></div>
            <button type="submit">{icon("sliders-horizontal")}Lọc</button></form>"""
        products = (
            '<div class="product-grid">' + "".join(self.product(r) for r in found.rows) + "</div>"
        )
        if not found.count:
            products = empty(
                "Không có sản phẩm phù hợp",
                "Thử từ khóa ngắn hơn hoặc xóa bộ lọc.",
                '<a class="button secondary" href="/catalog">Xem tất cả sản phẩm</a>',
            )
        params = {"q": q, "cluster": cluster, "category": category, "sort": sort}
        info = f'<div class="count"><b>{fmt_number(found.count)} bài đăng</b><span>Trang {found.page}/{found.pages}</span>'
        info += (
            '<a href="/catalog">Xóa bộ lọc</a>'
            if q or cluster or category or sort != "name"
            else ""
        )
        return self.layout(
            "Danh mục sản phẩm",
            page_head(
                "Danh mục sản phẩm",
                "Duyệt các bài đăng thuộc tập Train.",
                f'<a class="button secondary" href="/saved" data-bookmarks>{icon("bookmark")}Đã lưu</a>',
            )
            + form
            + info
            + "</div>"
            + products
            + pagination("/catalog", found.page, found.pages, params),
            "catalog",
        )

    def product_detail(self, lid):
        i = self.index
        if not self.catalog.is_catalog_id(lid):
            raise ValueError("Không tìm thấy sản phẩm trong Train.")
        row = i.id_to_idx[lid]
        c = int(i.labels[row])
        raw = i.info.iloc[row]
        back = f'<p class="breadcrumb"><a href="/catalog">Danh mục</a> / <a href="/cluster?c={c}">Cụm {c}</a></p>'
        actions = (
            bookmark(lid, i.names[row])
            + f'<a class="button" href="{link("/search", id=lid, mode="compare")}">{icon("git-compare-arrows")} So sánh hai cách tìm</a>'
        )
        description = (
            f'<div class="chips">{cluster_badge(c, self.name(c))}<span class="chip">{e(i.groups[row])}</span><span class="chip">{e(lid)}</span></div>'
            f'<p class="product-details">{e(raw.clean_text)}</p>'
        )
        tokens = "".join(
            f'<span class="chip">{e(t.replace("_", " "))}</span>'
            for t in dict.fromkeys(str(raw.tokens).split())
            if t
        )
        technical = f'<details class="panel tokens"><summary>Token dùng trong mô hình</summary><div class="chips">{tokens}</div></details>'
        similar = i.search("global", query_id=lid)
        cards = "".join(
            self.product(i.id_to_idx[r.listing_id], r.cosine_similarity, rank=int(r.rank))
            for r in similar.results.head(3).itertuples()
        )
        return self.layout(
            "Chi tiết sản phẩm",
            back
            + page_head(i.names[row], "", actions)
            + panel(
                "Mô tả gốc",
                f'<p class="raw-description">{e(raw.description or "Bài đăng không có mô tả.")}</p>',
                source_link(i.urls[row]),
            )
            + panel("Văn bản đã làm sạch", description)
            + technical
            + '<div class="panel-title"><h2>Sản phẩm tương đồng</h2>'
            + f'<a href="{link("/search", id=lid, mode="global")}">Xem Top 5 {icon("arrow-right")}</a></div>'
            + f'<div class="product-grid">{cards}</div>',
            "catalog",
        )

    def cluster(self, c, q="", page=1, sample=0):
        i = self.index
        title = title_row(self, c)
        caption = self.captions.loc[c] if title is None else title
        basis = "từ khóa dự phòng" if caption.needs_review else "caption"
        found = self.catalog.find(q, str(c), page=page)
        total = self.catalog.cluster_counts[c]
        review = (
            notice(self.review[c])
            if c in self.review
            else (
                notice(
                    "Caption gốc được module Topic Modeling đánh dấu cần rà soát. Giữ nguyên để đối chiếu."
                )
                if bool(caption.needs_review)
                else ""
            )
        )
        stats = "".join(
            [
                metric("Sản phẩm Train", total),
                metric("Tỷ trọng Train", f"{total / len(self.catalog_rows):.1%}"),
                metric("Bài chứa " + basis, int(caption.support_count), "Văn bản đã làm sạch"),
                metric(
                    "Tỷ lệ chứa " + basis,
                    f"{int(caption.support_count) / total:.1%}",
                    "Support, không phải độ chính xác",
                ),
            ]
        )
        keyword = (
            self.keywords[self.keywords.cluster_id == c]
            .sort_values("weight", ascending=False)
            .head(15)
        )
        kw_chart = bars(
            [
                (
                    str(r.keyword).replace("_", " "),
                    r.weight,
                    PALETTE[c % len(PALETTE)][0],
                    f"{r.weight:.4f}",
                )
                for r in keyword.itertuples()
            ]
        )
        composition = self.catalog.source_composition(c)
        comp = bars(
            [
                (g, n, PALETTE[c % len(PALETTE)][0], f"{n} · {n / total:.0%}")
                for g, n in composition.most_common()
            ],
            maximum=total,
        )
        reps = "".join(
            self.product(i.id_to_idx[r.listing_id], r.similarity, True, rank=int(r.rank))
            for r in self.reps[self.reps.cluster_id == c].sort_values("rank").itertuples()
        )
        image = cloud(self, c)
        representative_ids = set(self.reps[self.reps.cluster_id == c].listing_id)
        pool = [
            r for r in self.catalog_rows if i.labels[r] == c and i.ids[r] not in representative_ids
        ]
        random_rows = random.Random(sample).sample(pool, min(3, len(pool)))
        samples = panel(
            "Bài đăng lấy ngẫu nhiên",
            f'<p class="muted">Seed lấy mẫu {sample}. Loại danh sách đại diện để rà độ đa dạng.</p>'
            '<div class="product-grid">'
            + "".join(self.product(r, show_description=True) for r in random_rows)
            + "</div>",
            f'<a href="{link("/cluster", c=c, q=q, page=page, sample=(sample + 1) % 10000)}#random-sample">Lấy mẫu khác ↻</a>',
        )
        samples = '<div id="random-sample">' + samples + "</div>"
        visual = panel(
            "WordCloud",
            image
            + '<p class="muted" style="margin-top:9px">Từ khóa c-TF-IDF trên toàn cụm Train.</p>',
        ) + panel(
            "Danh mục nguồn trong cụm",
            comp
            + '<p class="muted">Danh mục nguồn dùng để diễn giải thêm. Nhóm chưa có nhãn chuẩn.</p>',
        )
        top = (
            '<div class="split"><div>'
            + visual
            + "</div>"
            + panel("Top từ khóa c-TF-IDF", kw_chart)
            + "</div>"
        )
        form = (
            f'<form action="/cluster#listing" class="inline-form"><input type="hidden" name="c" value="{c}"><input type="hidden" name="sample" value="{sample}">'
            f'<div class="field" style="flex:1"><label for="q">Lọc tên sản phẩm trong cụm</label><input id="q" name="q" value="{e(q)}" maxlength="200" placeholder="Tìm trong cụm"></div>'
            '<button style="align-self:end">Lọc</button></form>'
        )
        result = (
            '<div class="product-grid">' + "".join(self.product(r) for r in found.rows) + "</div>"
            if found.count
            else empty(
                "Không có bài đăng phù hợp",
                "Thử từ khóa khác.",
                f'<a class="button secondary" href="/cluster?c={c}">Xóa lọc</a>',
            )
        )
        listing = panel(
            "Danh sách sản phẩm",
            form
            + f'<p class="pagination-info">{found.count} kết quả · Trang {found.page}/{found.pages}</p>'
            + result
            + pagination("/cluster", found.page, found.pages, {"c": c, "q": q, "sample": sample}),
        )
        return self.layout(
            f"Cụm {c}",
            f'<p class="breadcrumb"><a href="/#cum-{c}">Khám phá</a> / Cụm {c}</p>'
            + page_head(
                display_name(self.name(c)),
                f"Cụm {c} · Cụm từ nổi bật theo c-TF-IDF trên Train",
                f'<a class="button secondary" href="{link("/catalog", cluster=c)}">Duyệt danh mục</a>',
            )
            + f'<div class="stats">{stats}</div>'
            + review
            + topic_evidence(self, c)
            + top
            + panel(
                "Sản phẩm đại diện",
                '<p class="muted">Xếp theo độ tương đồng cosine với tâm cụm.</p><div class="product-grid">'
                + reps
                + "</div>",
            )
            + samples
            + '<div id="listing">'
            + listing
            + "</div>",
            "catalog",
        )

    def captions_view(self):
        return render_captions(self)

    def search(self, lid="", text="", mode="compare", searched=False, title=""):
        return render_search(self, lid, text, mode, searched, title)

    def diagnostics(self, experiment="", k=None, sort="near", q="", page=1, lid=""):
        return render_diagnostics(self, experiment, k, sort, q, page, lid)
