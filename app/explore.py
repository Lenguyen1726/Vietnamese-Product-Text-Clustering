"""Prepare the Dev chart data payload, without modifying metrics."""

from __future__ import annotations

import json
import math

from app.presenters import ALGORITHMS, VECTORS, e, icon, option

MEASURES = (
    ("silhouette_cosine", "Silhouette ↑"),
    ("compactness_cosine", "Compactness ↓"),
    ("separation_cosine", "Separation ↑"),
    ("negative_silhouette_rate", "Tỷ lệ Silhouette âm ↓"),
    ("n_negative_silhouette", "Số bài Silhouette âm ↓"),
)


def dev_series(frame):
    """Never average a second time or replace an unavailable deviation with zero."""
    if not frame.split.eq("dev").all() or frame.duplicated(["experiment_id", "k"]).any():
        raise ValueError("Dữ liệu biểu đồ Dev không hợp lệ.")
    series = []
    for code, group in frame.groupby("experiment_id"):
        first = group.iloc[0]
        points = []
        for row in group.sort_values("k").to_dict("records"):
            means = [float(row[key + "_mean"]) for key, _ in MEASURES]
            stds = [float(row.get(key + "_std", float("nan"))) for key, _ in MEASURES]
            if not all(math.isfinite(v) for v in means):
                raise ValueError("Thiếu chỉ số Dev.")
            points.append(
                {
                    "k": int(row["k"]),
                    "n": int(row["n_runs"]),
                    "y": means,
                    "sd": [s if math.isfinite(s) else None for s in stds],
                }
            )
        if [p["k"] for p in points] != list(range(2, 11)):
            raise ValueError(f"Dữ liệu Dev {code} thiếu giá trị K từ 2 đến 10.")
        series.append(
            {
                "code": code,
                "vector": VECTORS[first.vectorization],
                "algorithm": ALGORITHMS[first.algorithm],
                "points": points,
            }
        )
    return series


def line_chart(view, experiment, compact=False, initial_k=None):
    initial_k = view.index.k if initial_k is None else initial_k
    current = view.experiments[view.experiments.experiment_id == experiment].iloc[0]
    data = [s for s in view.series if not compact or s["vector"] == VECTORS[current.vectorization]]
    payload = e(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    chosen = "vector|" + VECTORS[current.vectorization]
    groups = ""
    for field, title, values in [
        ("vector", "Cố định biểu diễn", VECTORS),
        ("algorithm", "Cố định thuật toán", ALGORITHMS),
    ]:
        modes = "".join(option(field + "|" + v, v, chosen) for v in values.values())
        groups += f'<optgroup label="{title}">{modes}</optgroup>'
    metrics = "".join(option(j, label, 0) for j, (_, label) in enumerate(MEASURES))
    if compact:
        head = (
            '<div class="panel-title"><h2>So sánh thuật toán</h2>'
            f'<a href="/evaluation">Chi tiết {icon("arrow-up-right")}</a></div>'
            f'<p class="hint">Silhouette theo K · {e(VECTORS[current.vectorization])} · Dev</p>'
        )
    else:
        head = f"""<div class="chart-head"><div><h2>So sánh theo số cụm K</h2>
          <p class="hint">Dev · K = 2 đến K = 10 · <span data-method></span></p></div>
          <div class="control-pair"><div><label for="group">Giữ cố định</label>
          <select id="group">{groups}</select></div>
          <div><label for="measure">Chỉ số</label><select id="measure">{metrics}</select></div></div></div>"""
    more = (
        ""
        if compact
        else """<p class="hint" data-definition></p>
        <div class="delta"><label for="baseline-k">So với K</label><select id="baseline-k">"""
        + "".join(option(k, k, 2) for k in range(2, 11))
        + """</select>
        <div class="diff"></div></div>
        <details class="numbers"><summary>Xem số liệu từng K và độ lệch chuẩn</summary>
        <p class="hint">Trung bình ± độ lệch chuẩn qua các lần chạy (nếu có trong CSV). Với một lần chạy hoặc chỉ số thiếu độ lệch chuẩn, chỉ hiển thị giá trị đã lưu.</p>
        <div data-table></div></details>"""
    )
    return f"""<section class="panel lines{" preview" if compact else ""}" data-lines="{payload}"
        data-fixed="{e(chosen)}" data-selected="{e(experiment)}" data-k="{initial_k}">
        {head}<div class="legend" role="group" aria-label="Bật hoặc tắt đường so sánh"></div>
        <div class="plot" tabindex="0" role="slider" aria-label="Số cụm K, dùng phím mũi tên để đọc giá trị"
          aria-valuemin="2" aria-valuemax="10" aria-valuenow="{initial_k}"></div>
        <div class="readout" aria-live="polite"></div>{more}
        <noscript><a href="/download?f=experiments">Tải số liệu Dev để xem từng K</a></noscript></section>"""
