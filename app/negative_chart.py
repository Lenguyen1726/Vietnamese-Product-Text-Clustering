"""Grouped chart, always at common K, same Dev IDs and seed 0."""

import math

from app.dev_data import K_RANGE
from app.presenters import ALGORITHMS, VECTORS, e, icon, link, option, table, trow
from src.evaluation.experiment_comparison import EXPERIMENTS


def negative_chart(view, k, unit):
    if unit not in ("count", "rate") or k not in K_RANGE:
        raise ValueError("Chọn K từ 2 đến 10 và số bài hoặc tỷ lệ.")
    grid = view.dev.grid.xs(k, level="k")
    percent = unit == "rate"
    n = int(grid.n_samples.iloc[0])
    peak = int(grid.n_negative_silhouette.max()) * (100 / n if percent else 1)
    step = max(1, math.ceil(peak / 4))
    top = step * 4
    ticks = "".join(f"<span>{j * step}{'%' if percent else ''}</span>" for j in range(4, -1, -1))
    legend = "".join(
        f'<span class="series-{a}"><i></i>{e(name)}</span>' for a, name in ALGORITHMS.items()
    )
    groups = []
    for vector, title in VECTORS.items():
        bars = []
        for algorithm, label in ALGORITHMS.items():
            code = EXPERIMENTS[(vector, algorithm)]
            row = grid.loc[code]
            count = int(row.n_negative_silhouette)
            rate = 100 * count / n
            pct = f"{rate:.1f}%".replace(".", ",")
            value = rate if percent else count
            text = pct if percent else str(count)
            tip = f"{code} · {title} + {label} · {count}/{n} bài ({pct})"
            href = link("/diagnostics", experiment=code, k=k, sort="negative")
            bars.append(f'''<a class="neg-bar series-{algorithm}" href="{href}" title="{e(tip)}"
                    aria-label="{e(tip)}" data-code="{code}" data-count="{count}">
                <span style="height:{100 * value / top:.5f}%"><b>{text}</b></span><em>{code}</em></a>''')
        groups.append(f'<div class="neg-group">{"".join(bars)}<strong>{title}</strong></div>')
    switches = "".join(
        f'<a href="{link("/evaluation", k=k, unit=u)}#negative" aria-current="{str(u == unit).lower()}">{label}</a>'
        for u, label in [("count", "Số bài"), ("rate", "Tỷ lệ")]
    )
    choices = "".join(option(i, f"K = {i}", k) for i in K_RANGE)
    detail_rows = [
        trow(
            [
                code,
                VECTORS[row.vectorization],
                ALGORITHMS[row.algorithm],
                n,
                int(row.n_negative_silhouette),
                f"{row.negative_silhouette_rate:.2%}".replace(".", ","),
            ]
        )
        for code, row in grid.sort_index().iterrows()
    ]
    exact = table(
        ["Tổ hợp", "Biểu diễn", "Thuật toán", "N", "Số bài âm", "Tỷ lệ âm"],
        detail_rows,
        label=f"Silhouette âm trên Dev, K={k}, seed 0",
    )
    return f'''<section class="panel negative-chart" id="negative">
      <div class="neg-header"><div><h2>Silhouette âm theo 9 tổ hợp</h2>
      <p class="muted">Cùng {n} bài Dev · K = {k} · seed 0</p></div>
      <div class="neg-actions"><form action="/evaluation#negative" class="k-select">
        <input type="hidden" name="unit" value="{unit}">
        <select name="k" aria-label="K chung cho biểu đồ cột">{choices}</select><button>Áp dụng</button>
      </form><div class="neg-units">{switches}</div></div></div>
      <div class="neg-key">{legend}</div>
      <div class="neg-chart"><div class="neg-axis">{ticks}</div>
      <div class="neg-columns">{"".join(groups)}</div></div>
      <p class="hint">Chọn một cột để xem bài có s(i) &lt; 0. Số liệu của seed 0 có thể khác đường trung bình qua các seed.</p>
      <details class="neg-table"><summary>Bảng số lượng và tỷ lệ · K = {k}</summary>{exact}</details>
      <div class="neg-foot"><a href="{link("/diagnostics", k=k, experiment=view.cfg["global_candidate"]["experiment_id"], sort="near")}">
      Xem bài gần ranh giới {icon("arrow-right")}</a>
      <a href="/download?f=seed0">{icon("download")} Tải CSV 9 tổ hợp</a></div>
    </section>'''
