"""TV3. Aggregate repeated runs, choose K on Dev and keep actual seed labels separate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["split", "vectorization", "algorithm", "k"]
METRICS = (
    "compactness_cosine",
    "separation_cosine",
    "silhouette_cosine",
    "negative_silhouette_rate",
)
# Table 3.1 of the project outline.
EXPERIMENTS = {
    ("tfidf", "kmeans"): "T1",
    ("tfidf", "agglomerative"): "T2",
    ("word2vec", "kmeans"): "T3",
    ("word2vec", "agglomerative"): "T4",
    ("phobert", "kmeans"): "T5",
    ("phobert", "agglomerative"): "T6",
    ("tfidf", "kmedoids"): "T7",
    ("word2vec", "kmedoids"): "T8",
    ("phobert", "kmedoids"): "T9",
}


def aggregate_experiment_results(metrics_frame: pd.DataFrame) -> pd.DataFrame:
    required = set(KEYS + ["seed", "silhouette_cosine"])
    missing = required.difference(metrics_frame.columns)
    if missing:
        raise ValueError(f"Thiếu cột {sorted(missing)}.")
    frame = metrics_frame.copy()
    if frame[KEYS + ["seed"]].isna().any().any() or frame.duplicated(KEYS + ["seed"]).any():
        raise ValueError("Khóa kết quả thiếu hoặc trùng seed trong một cấu hình.")
    ok = np.isfinite(frame["silhouette_cosine"])
    if "status" in frame:
        ok &= frame["status"].eq("ok")
    fields = [
        c
        for c in (
            *METRICS,
            "elapsed_seconds",
            "clustering_seconds",
            "n_samples",
            "n_clusters",
            "n_singleton_clusters",
            "n_negative_silhouette",
            "min_cluster_size",
            "median_cluster_size",
            "max_cluster_size",
        )
        if c in frame
    ]
    frame["_ok"] = ok.astype(int)
    frame[fields] = frame[fields].where(ok, axis=0)
    agg = {"n_runs": ("_ok", "sum"), "n_attempted": ("seed", "size")}
    for name in fields:
        agg[name + "_mean"] = (name, "mean")
        if name in METRICS or name.endswith("_seconds"):
            agg[name + "_std"] = (name, "std")
    # Keep a record of incomplete configurations but do not rank them.
    out = frame.groupby(KEYS, as_index=False).agg(**agg)
    out["eligible"] = out["n_runs"].eq(out["n_attempted"]) & out["n_runs"].gt(0)
    out["experiment_id"] = [
        EXPERIMENTS.get(key, "") for key in zip(out["vectorization"], out["algorithm"])
    ]
    return out.sort_values(["split", "experiment_id", "k"]).reset_index(drop=True)


def rank_dev(comparison: pd.DataFrame) -> pd.DataFrame:
    if comparison.empty:
        return comparison.copy()
    if "split" not in comparison:
        raise ValueError("Comparison thiếu cột split.")
    if "silhouette_cosine_mean" not in comparison:
        return comparison.iloc[:0].copy()
    # Only Dev can determine the ranking, including older files labelled "Dev".
    dev = comparison["split"].astype(str).str.strip().str.lower().eq("dev")
    valid = dev & np.isfinite(comparison["silhouette_cosine_mean"])
    if "eligible" in comparison:
        valid &= comparison["eligible"].eq(True)
    return (
        comparison.loc[valid]
        .sort_values(
            ["silhouette_cosine_mean", "k", "vectorization", "algorithm"],
            ascending=[False, True, True, True],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def best_k_by_experiment(comparison: pd.DataFrame) -> pd.DataFrame:
    ranked = rank_dev(comparison)
    # Keep the full winning row, including missing standard deviations for single runs.
    return ranked.drop_duplicates(["vectorization", "algorithm"]).reset_index(drop=True)


def select_candidate_configuration(comparison: pd.DataFrame) -> dict:
    best = best_k_by_experiment(comparison)
    if best.empty:
        return {
            "selection_status": "not_available",
            "selection_split": "dev",
            "global_candidate": None,
            "per_experiment_best": [],
        }
    records = best.astype(object).where(best.notna(), None).to_dict(orient="records")
    return {
        "selection_status": "selected_on_dev",
        "selection_split": "dev",
        "primary_criterion": "highest mean cosine Silhouette across seeds",
        "tie_break": "smaller K",
        "global_candidate": records[0],
        "per_experiment_best": records,
        "warning": "Chọn trên Dev theo điểm trung bình. Nhãn bàn giao thuộc một seed cụ thể.",
    }


def save_comparison(metrics_csv: Path, output_dir: Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = aggregate_experiment_results(pd.read_csv(metrics_csv))
    selection = select_candidate_configuration(comparison)
    for name, frame in [
        ("experiment_comparison", comparison),
        ("selection_candidates", rank_dev(comparison)),
        ("best_configuration_by_algorithm_vectorization", best_k_by_experiment(comparison)),
    ]:
        frame.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    (output_dir / "selected_configuration.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return comparison, selection
