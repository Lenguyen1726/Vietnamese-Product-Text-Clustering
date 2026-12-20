"""Use saved seed-0 labels to export original cosine metrics and Train keywords."""

import numpy as np
import pandas as pd

from src.evaluation.clustering_metrics import compute_clustering_metrics
from src.evaluation.experiment_comparison import EXPERIMENTS
from src.topics.keywords import extract_keywords


def check_metrics(actual, stored):
    for key in (
        "n_samples",
        "n_negative_silhouette",
        "negative_silhouette_rate",
        "compactness_cosine",
        "separation_cosine",
        "silhouette_cosine",
    ):
        if not np.isclose(actual[key], stored[key], atol=1e-8, rtol=1e-7):
            raise ValueError(f"{stored.name} khác kết quả đã lưu ở {key}")


def analyse(labels, metrics, listings, vectors):
    """Return Dev details for seed 0 and separate Train terms for each run."""
    if (
        not metrics.split.eq("dev").all()
        or not metrics.seed.eq(0).all()
        or not labels.seed.eq(0).all()
        or not labels.split.isin(["dev", "train"]).all()
        or set(labels.run_id) != set(metrics.run_id)
    ):
        raise ValueError("Cần đúng các lượt seed 0 và kết quả đánh giá Dev.")
    by_run = metrics.set_index("run_id", verify_integrity=True)
    declared = set()
    details, terms = [], []
    for run, group in labels.groupby("run_id", sort=True):
        metric = by_run.loc[run]
        vector = metric.vectorization
        code = EXPERIMENTS[(vector, metric.algorithm)]
        key = (code, int(metric.k))
        if key in declared or metric.experiment_id != code or metric.status != "ok":
            raise ValueError("Trùng hoặc sai mã thực nghiệm.")
        declared.add(key)
        matrix, meta = vectors[vector]
        for col in ["vectorization", "algorithm", "k"]:
            if not group[col].eq(metric[col]).all():
                raise ValueError(f"{run} không khớp cấu hình.")
        train = group[group.split.eq("train")]
        dev = group[group.split.eq("dev")]
        for part, split in [(train, "train"), (dev, "dev")]:
            expected = meta.loc[meta.split.eq(split), "listing_id"]
            if not part.listing_id.is_unique or set(part.listing_id) != set(expected):
                raise ValueError(f"{run} sai tập mã {split}.")
        text = listings.loc[train.listing_id, "clean_text"].tolist()
        kw = extract_keywords(text, train.cluster_id.tolist(), top_n=8)
        terms.append(kw.assign(run_id=run))
        positions = pd.Index(meta.listing_id).get_indexer(dev.listing_id)
        values, points = compute_clustering_metrics(
            matrix[positions],
            dev.cluster_id.to_numpy(),
            ids=dev.listing_id.to_numpy(),
            return_samples=True,
        )
        check_metrics(values, metric)
        details.append(points.assign(run_id=run))
    if declared != {(code, k) for code in EXPERIMENTS.values() for k in range(2, 11)}:
        raise ValueError("Thiếu tổ hợp hoặc giá trị K.")
    return pd.concat(details, ignore_index=True), pd.concat(terms, ignore_index=True)
