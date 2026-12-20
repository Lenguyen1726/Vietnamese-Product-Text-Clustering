"""Validated read-only Dev views. No Dev text is added to the retrieval index."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.catalog_data import normalize_search
from app.frozen_index import ROOT
from src.evaluation.experiment_comparison import EXPERIMENTS

APP_DATA = ROOT / "artifacts/app_dev"
CODES = tuple(EXPERIMENTS.values())
K_RANGE = range(2, 11)


def validate_grid(metrics):
    if not metrics.split.eq("dev").all():
        raise ValueError("Chỉ nhận số liệu Dev.")
    grid = metrics.loc[metrics.seed.eq(0)].copy()
    expected = {(c, k) for c in CODES for k in K_RANGE}
    keys = set(zip(grid.experiment_id, grid.k))
    if keys != expected or len(grid) != len(expected) or not grid.run_id.is_unique:
        raise ValueError("Bảng Dev phải có đủ 9 tổ hợp tại mỗi K, seed 0.")
    if not all(
        EXPERIMENTS.get((r.vectorization, r.algorithm)) == r.experiment_id
        for r in grid.itertuples()
    ):
        raise ValueError("Mã tổ hợp không khớp.")
    n = grid.n_samples
    m = grid.n_negative_silhouette
    if (
        not grid.status.eq("ok").all()
        or n.nunique() != 1
        or not (n > 0).all()
        or not ((m >= 0) & (m <= n) & (m % 1 == 0)).all()
        or not np.allclose(m / n, grid.negative_silhouette_rate)
    ):
        raise ValueError("Số lượng và tỷ lệ Silhouette âm không khớp.")
    return grid.set_index(["experiment_id", "k"]).sort_index()


def validate_points(points, grid, dev_ids):
    by_run = grid.reset_index().set_index("run_id")
    if set(points.run_id) != set(by_run.index) or not points.listing_id.isin(dev_ids).all():
        raise ValueError("Phát hiện bài ngoài Dev hoặc sai phiên bản.")
    if points.duplicated(["run_id", "listing_id"]).any():
        raise ValueError("Trùng mã bài Dev trong cùng lần chạy.")
    grouped = points.groupby("run_id")
    if len(dev_ids) != by_run.n_samples.iloc[0] or not grouped.size().eq(len(dev_ids)).all():
        raise ValueError("Các tổ hợp phải có cùng tập mã Dev.")
    actual = points.silhouette.lt(0).groupby(points.run_id).sum()
    if not actual.eq(by_run.n_negative_silhouette).all():
        raise ValueError("Số điểm âm khác CSV đánh giá.")
    if (
        not np.isfinite(points.silhouette).all()
        or (points.cluster_id == points.nearest_other_cluster).any()
    ):
        raise ValueError("Điểm hoặc cụm lân cận không hợp lệ.")
    if not np.allclose(
        grouped.silhouette.mean().reindex(by_run.index), by_run.silhouette_cosine, atol=1e-8
    ):
        raise ValueError("Silhouette trung bình khác CSV đánh giá.")


class DevData:
    def __init__(self, evaluation_dir, directory=APP_DATA):
        self.grid = validate_grid(pd.read_csv(evaluation_dir / "clustering_metrics.csv"))
        self.path = directory
        self.ready = all(
            (directory / f).is_file() for f in ("dev_points.csv", "train_keywords.csv")
        )
        if not self.ready:
            return
        split = pd.read_csv(ROOT / "data/processed/splits.csv").set_index(
            "listing_id", verify_integrity=True
        )
        ids = split.index[split.split.eq("dev")]
        points = pd.read_csv(directory / "dev_points.csv")
        validate_points(points, self.grid, ids)
        info = pd.read_csv(
            ROOT / "data/processed/listings_clean.csv",
            usecols=["listing_id", "product_name", "description", "url"],
        ).set_index("listing_id", verify_integrity=True)
        self.listings = info.loc[ids].fillna("")
        self.listings["lookup"] = (self.listings.product_name + " " + self.listings.index).map(
            normalize_search
        )
        self.runs = {run: frame.set_index("listing_id") for run, frame in points.groupby("run_id")}
        keywords = pd.read_csv(directory / "train_keywords.csv", keep_default_na=False)
        self.terms = (
            keywords.sort_values("rank").groupby(["run_id", "cluster_id"]).keyword.agg(tuple)
        )

    def cases(self, code, k, sort, query):
        if sort not in ("negative", "near", "positive"):
            raise ValueError("Chọn lại chế độ xem.")
        run = self.grid.loc[(code, k)].run_id
        rows = self.runs[run]
        # Singleton s(i)=0 is a convention, not evidence of a boundary.
        rows = rows.loc[rows.a_i.notna()]
        if sort == "negative":
            rows = rows.loc[rows.silhouette.lt(0)]
        elif sort == "positive":
            rows = rows.loc[rows.silhouette.ge(0)]
        if query.strip():
            match = self.listings.lookup.str.contains(normalize_search(query), regex=False)
            rows = rows.loc[rows.index.isin(match.index[match])]
        if sort == "near":
            return rows.sort_values("silhouette", key=abs, kind="stable")
        return rows.sort_values("silhouette", kind="stable")
