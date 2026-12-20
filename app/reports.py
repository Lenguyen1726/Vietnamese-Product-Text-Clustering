"""Model evaluation, data quality and methodology pages."""

import pandas as pd

from app.explore import line_chart
from app.negative_chart import negative_chart
from app.presenters import (
    ALGORITHMS,
    VECTORS,
    e,
    metric,
    notice,
    page_head,
    panel,
    table,
    trow,
)


class ReportViews:
    """Read-only reports sharing the catalog's validated data."""

    def data_quality(self):
        root = self.evaluation_dir.parent / "eda"
        summary = pd.read_csv(root / "eda_summary.csv")
        data = table(
            ["Chỉ số", "Giá trị"],
            [trow([r.chi_so, f"{r.gia_tri:g}"]) for r in summary.itertuples()],
        )
        plots = "".join(
            panel(
                title,
                f'<img class="eda-image" loading="lazy" src="/eda-image?name={name}" alt="{title}">',
            )
            for title, name in [
                ("Phân bố ngành hàng", "category_distribution"),
                ("Độ dài mô tả", "description_length_distribution"),
                ("Độ dài tiêu đề", "title_length_distribution"),
                ("Thiếu mô tả", "missing_description"),
                ("Tần suất từ", "word_frequency"),
            ]
        )
        return self.layout(
            "Khám phá dữ liệu",
            page_head(
                "Khám phá dữ liệu (EDA)", "Các bảng và biểu đồ do module EDA của nhóm xuất ra."
            )
            + panel("Tóm tắt dữ liệu", data)
            + '<div class="split">'
            + plots
            + "</div>",
            "quality",
        )

    def evaluation(self, experiment="", k=None, unit="count"):
        m = self.cfg["global_candidate"]
        i = self.index
        experiment = experiment or m["experiment_id"]
        allowed = set(self.experiments.experiment_id)
        if experiment not in allowed:
            raise ValueError("Tổ hợp thực nghiệm không hợp lệ.")
        stats = "".join(
            [
                metric(
                    "Silhouette trung bình",
                    f"{m['silhouette_cosine_mean']:.6f}",
                    f"{int(m['n_runs'])} lần chạy · K={i.k}",
                ),
                metric("Compactness", f"{m['compactness_cosine_mean']:.4f}", "↓ nhỏ hơn tốt hơn"),
                metric("Separation", f"{m['separation_cosine_mean']:.4f}", "↑ lớn hơn tốt hơn"),
                metric(
                    "Silhouette âm",
                    f"{m['negative_silhouette_rate_mean']:.1%}",
                    "Dev · trung bình seed",
                ),
            ]
        )
        rows = []
        for r in self.comparison.sort_values("experiment_id").itertuples():
            rows.append(
                trow(
                    [
                        r.experiment_id,
                        VECTORS[r.vectorization],
                        ALGORITHMS[r.algorithm],
                        int(r.k),
                        f"{r.compactness_cosine_mean:.4f}",
                        f"{r.separation_cosine_mean:.4f}",
                        f"{r.silhouette_cosine_mean:.4f}",
                        f"{r.negative_silhouette_rate_mean:.1%}",
                    ],
                    best=r.experiment_id == m["experiment_id"],
                )
            )
        besttable = table(
            [
                "Tổ hợp",
                "Biểu diễn",
                "Thuật toán",
                "K",
                "Compactness ↓",
                "Separation ↑",
                "Silhouette ↑",
                "Silhouette âm",
            ],
            rows,
            label="Chín tổ hợp tốt nhất trên Dev",
        )
        frozen = self.cfg["selected_run_dev"]
        actual = panel(
            "Cấu hình ứng dụng",
            f'<div class="chips"><span class="badge">{e(self.model_label)}</span><span class="chip">K={i.k}</span><span class="chip">seed={i.seed}</span><span class="chip">Run: {e(i.run_id)}</span></div>'
            f'<p class="muted" style="margin-top:9px">Seed bàn giao: Silhouette {frozen["silhouette_cosine"]:.6f}, {self.cfg["n_negative_dev"]}/{self.cfg["n_dev"]} điểm âm. Bốn chỉ số phía trên là trung bình qua các seed.</p>'
            '<a class="button secondary" href="/diagnostics?sort=negative">Xem điểm Silhouette âm</a> <a class="button secondary" href="/retrieval-evaluation">Kiểm tra Top 5 trên Dev</a>',
        )
        return self.layout(
            "Đánh giá mô hình",
            page_head(
                "Kết quả thực nghiệm",
                f"{self.cfg['n_evaluation_runs']} lượt chạy · {len(self.experiments)} cấu hình · {self.cfg['n_dev']} mẫu Dev · Khoảng cách cosine",
                '<a class="button" href="#negative">Biểu đồ 9 tổ hợp</a><a class="button secondary" href="/download?f=experiments">Tải CSV thực nghiệm</a>',
            )
            + line_chart(self, experiment, initial_k=k)
            + negative_chart(self, self.index.k if k is None else k, unit)
            + f'<h2 class="subhead">Cấu hình đã chọn · {e(self.model_label)} · K&nbsp;=&nbsp;{i.k}</h2><div class="stats">{stats}</div>'
            + actual
            + panel(
                "K tốt nhất trên Dev của 9 tổ hợp",
                '<p class="muted">T1–T9 được so sánh ngang hàng. Bảng này dùng K tốt nhất riêng cho từng tổ hợp. Biểu đồ cột phía trên dùng một K chung.</p>'
                + besttable,
                '<a href="/download?f=best">Tải CSV</a>',
            )
            + notice(
                "Silhouette âm cho thấy điểm có khoảng cách trung bình tới cụm khác nhỏ hơn cụm đang gán. Không diễn giải là tỷ lệ sai nhãn."
            ),
            "evaluation",
        )

    def retrieval_evaluation(self):
        path = self.evaluation_dir / "retrieval_dev_smoke.csv"
        frame = pd.read_csv(path)
        rows = [trow([r.query_id, r.mode, r.status, r.n_results]) for r in frame.itertuples()]
        return self.layout(
            "Kiểm tra Retrieval",
            page_head(
                "Kiểm tra Retrieval",
                "Smoke test đã lưu của bản CORE-VERIFIED trên 10 truy vấn Dev, hai chế độ.",
            )
            + panel(
                "Kết quả kiểm tra", table(["Mã Dev", "Chế độ", "Trạng thái", "Số kết quả"], rows)
            )
            + notice(
                "Smoke gốc loại Test khỏi tập ứng viên; app chỉ dùng Train. Đây là kiểm tra chạy, chưa đo mức liên quan ngữ nghĩa."
            ),
            "evaluation",
        )

    def methodology(self):
        flow = '<div class="flow"><span>Thu thập</span><b>→</b><span>Tiền xử lý</span><b>→</b><span>Vectorization</span><b>→</b><span>Clustering</span><b>→</b><span>Dev chọn cấu hình</span><b>→</b><span>Topic + Retrieval</span></div>'
        sources = panel(
            "Quy trình đồ án",
            flow
            + '<p class="muted" style="margin-top:14px">So sánh ngang hàng 9 tổ hợp T1–T9. Mỗi bộ biểu diễn TF-IDF, Word2Vec, PhoBERT được kết hợp với cả K-Means, Agglomerative và K-Medoids.</p>',
        )
        split = panel(
            "Nguyên tắc dữ liệu",
            f'<dl class="metric-list"><div><dt>Train</dt><dd>{self.cfg["n_train"]}</dd></div><div><dt>Dev</dt><dd>{self.cfg["n_dev"]}</dd></div></dl><p>Fit trên Train, chọn K và cấu hình trên Dev. Test khóa và không xuất hiện trong danh mục. App dùng nhãn Train và vector đã lưu, không fit lại khi mở.</p>',
        )
        metrics = panel(
            "Ý nghĩa chỉ số",
            '<dl><dt><strong>Compactness</strong></dt><dd>Trung bình khoảng cách trong cụm; nhỏ hơn tốt hơn.</dd><dt><strong>Separation</strong></dt><dd>Khoảng cách trung bình đến cụm khác gần nhất; lớn hơn tốt hơn.</dd><dt><strong>Silhouette</strong></dt><dd>(b(i) − a(i)) / max(a(i), b(i)), đánh giá độ tách theo khoảng cách đang dùng.</dd></dl><p class="muted">Đối chiếu cách tính trong src/evaluation/clustering_metrics.py của nhóm. Chỉ số nội tại, không phải accuracy.</p>',
        )
        results = panel(
            "Mô hình triển khai",
            f'<p><strong>{e(self.model_label)} · K={self.index.k}, seed={self.index.seed}</strong></p><p class="muted">{e(self.cfg["assignment_rule"])}</p><p>Caption gợi ý xếp hạng cụm từ 2–5 từ trong tiêu đề Train bằng c-TF-IDF. Giữ caption gốc, WordCloud và bài đại diện để đối chiếu. Retrieval xếp hạng bằng cosine similarity.</p>',
        )
        return self.layout(
            "Phương pháp",
            page_head(
                "Phương pháp & phạm vi", "Cấu hình đã chọn trên Dev và quy tắc sử dụng dữ liệu."
            )
            + sources
            + '<div class="split">'
            + split
            + metrics
            + "</div>"
            + results,
            "methodology",
        )
