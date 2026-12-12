from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


METRICS = (
    "compactness_cosine",
    "separation_cosine",
    "silhouette_cosine",
    "negative_silhouette_rate",
)


def aggregate_experiment_results(metrics_frame: pd.DataFrame) -> pd.DataFrame:
    required = {"vectorization", "algorithm", "k", "seed", "split"}
    missing = required - set(metrics_frame.columns)
    if missing:
        raise ValueError(f"metrics DataFrame thiếu cột: {sorted(missing)}")

    frame = metrics_frame.copy()
    if "status" in frame.columns:
        frame = frame.loc[frame["status"].eq("ok")].copy()
    if frame.empty:
        return pd.DataFrame()

    aggregations = {}
    for metric in METRICS:
        if metric in frame.columns:
            aggregations[f"{metric}_mean"] = (metric, "mean")
            aggregations[f"{metric}_std"] = (metric, "std")
    for optional in (
        "n_samples", "n_clusters", "n_singleton_clusters", "n_negative_silhouette",
        "min_cluster_size", "median_cluster_size", "max_cluster_size",
    ):
        if optional in frame.columns:
            aggregations[f"{optional}_mean"] = (optional, "mean")
    if "elapsed_seconds" in frame.columns:
        aggregations["elapsed_seconds_mean"] = ("elapsed_seconds", "mean")
        aggregations["elapsed_seconds_std"] = ("elapsed_seconds", "std")

    grouped = (
        frame.groupby(["split", "vectorization", "algorithm", "k"], dropna=False)
        .agg(**aggregations)
        .reset_index()
    )
    run_counts = (
        frame.groupby(["split", "vectorization", "algorithm", "k"], dropna=False)["seed"]
        .nunique()
        .rename("n_runs")
        .reset_index()
    )
    grouped = grouped.merge(
        run_counts,
        on=["split", "vectorization", "algorithm", "k"],
        how="left",
        validate="one_to_one",
    )
    return grouped.sort_values(
        ["split", "vectorization", "algorithm", "k"]
    ).reset_index(drop=True)


def best_k_by_experiment(comparison: pd.DataFrame) -> pd.DataFrame:
    if comparison.empty:
        return pd.DataFrame()
    valid = comparison.loc[
        comparison.get("silhouette_cosine_mean", pd.Series(index=comparison.index, dtype=float)).notna()
    ].copy()
    if valid.empty:
        return pd.DataFrame()
    # Primary criterion: highest mean dev Silhouette. Tie-break: smaller K.
    valid = valid.sort_values(
        ["vectorization", "algorithm", "silhouette_cosine_mean", "k"],
        ascending=[True, True, False, True],
        kind="stable",
    )
    return valid.groupby(["vectorization", "algorithm"], as_index=False).first()


def select_candidate_configuration(comparison: pd.DataFrame) -> Dict:
    best_by_experiment = best_k_by_experiment(comparison)
    if best_by_experiment.empty:
        return {
            "selection_status": "not_available",
            "reason": "Không có cấu hình hợp lệ để lựa chọn trên Dev.",
            "global_candidate": None,
            "per_experiment_best": [],
        }

    ordered = best_by_experiment.sort_values(
        ["silhouette_cosine_mean", "k"],
        ascending=[False, True],
        kind="stable",
    )
    candidate = ordered.iloc[0].to_dict()

    def json_safe(value):
        if pd.isna(value):
            return None
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        return value

    candidate = {key: json_safe(value) for key, value in candidate.items()}
    per_experiment = []
    for _, row in best_by_experiment.iterrows():
        per_experiment.append({key: json_safe(value) for key, value in row.to_dict().items()})

    return {
        "selection_status": "metric_based_candidate_requires_qualitative_review",
        "selection_split": "dev",
        "primary_criterion": "highest mean cosine Silhouette",
        "tie_break": "smaller K",
        "secondary_review_required": [
            "Compactness and Separation",
            "minimum and maximum cluster sizes",
            "stability across seeds",
            "caption/keyword interpretability",
            "retrieval coverage and query latency",
        ],
        "warning": (
            "Đây là ứng viên theo chỉ số nội tại trên Dev, chưa phải cấu hình triển khai cuối "
            "cho đến khi rà soát nội dung cụm và Retrieval."
        ),
        "global_candidate": candidate,
        "per_experiment_best": per_experiment,
    }


def save_comparison(metrics_csv: Path, output_dir: Path):
    metrics_csv, output_dir = Path(metrics_csv), Path(output_dir)
    metrics = pd.read_csv(metrics_csv)
    comparison = aggregate_experiment_results(metrics)
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = output_dir / "experiment_comparison.csv"
    comparison.to_csv(comparison_path, index=False, encoding="utf-8-sig")
    selection = select_candidate_configuration(comparison)
    with (output_dir / "selected_configuration.json").open("w", encoding="utf-8") as file:
        json.dump(selection, file, ensure_ascii=False, indent=2)
    return comparison, selection
