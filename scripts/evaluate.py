from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.clustering_metrics import compute_clustering_metrics
from src.evaluation.experiment_comparison import (
    aggregate_experiment_results,
    best_k_by_experiment,
    select_candidate_configuration,
)
from src.utils.experiment_io import load_aligned_vectors, make_default_specs

LOGGER = logging.getLogger("evaluate")


def _parse_csv_list(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def evaluate_labels(
    aligned_vectors,
    labels_frame: pd.DataFrame,
    split: str = "dev",
    working_memory: int = 256,
):
    required = {"listing_id", "split", "vectorization", "algorithm", "k", "seed", "cluster_id"}
    missing = required - set(labels_frame.columns)
    if missing:
        raise ValueError(f"Cluster labels thiếu cột: {sorted(missing)}")

    selected_labels = labels_frame.loc[labels_frame["split"].astype(str).str.lower() == split].copy()
    if selected_labels.empty:
        raise ValueError(
            f"Không có labels cho split='{split}'. "
            "Với test, chỉ chạy sau khi khóa cấu hình và dùng --include-test ở run_clustering.py."
        )

    metrics_rows = []
    negative_rows = []

    for vectorization, (X, meta) in aligned_vectors.items():
        vector_labels = selected_labels.loc[
            selected_labels["vectorization"] == vectorization
        ]
        if vector_labels.empty:
            continue
        id_to_row = {
            str(listing_id): index
            for index, listing_id in enumerate(meta["listing_id"].astype(str).tolist())
        }

        group_columns = ["algorithm", "k", "seed"]
        for (algorithm, k, seed), group in vector_labels.groupby(group_columns):
            group = group.drop_duplicates(subset=["listing_id"])
            ids = [str(value) for value in group["listing_id"].tolist()]
            missing_ids = [value for value in ids if value not in id_to_row]
            if missing_ids:
                LOGGER.warning(
                    "Bỏ %d IDs không có vector hợp lệ cho %s: %s",
                    len(missing_ids), vectorization, missing_ids[:5]
                )
            kept = [(listing_id, id_to_row[listing_id]) for listing_id in ids if listing_id in id_to_row]
            if not kept:
                continue
            kept_ids = [item[0] for item in kept]
            row_indices = [item[1] for item in kept]
            labels_lookup = group.set_index("listing_id")["cluster_id"]
            y = np.asarray([labels_lookup.loc[item] for item in kept_ids])
            X_eval = X[row_indices]

            started = time.perf_counter()
            try:
                metric_values, details = compute_clustering_metrics(
                    X_eval,
                    y,
                    ids=kept_ids,
                    working_memory=working_memory,
                    return_samples=True,
                )
                status = metric_values.get("status", "ok")
                error = metric_values.get("status_detail", "")
            except Exception as exc:
                metric_values = {
                    "n_samples": len(kept_ids),
                    "n_clusters": int(len(np.unique(y))),
                    "compactness_cosine": np.nan,
                    "separation_cosine": np.nan,
                    "silhouette_cosine": np.nan,
                    "n_singleton_clusters": np.nan,
                    "n_singleton_samples": np.nan,
                    "n_negative_silhouette": np.nan,
                    "negative_silhouette_rate": np.nan,
                }
                details = pd.DataFrame()
                status = "failed"
                error = f"{type(exc).__name__}: {exc}"

            row = {
                "split": split,
                "vectorization": vectorization,
                "algorithm": algorithm,
                "k": int(k),
                "seed": int(seed),
                **metric_values,
                "elapsed_seconds": float(time.perf_counter() - started),
                "status": status,
                "error": error,
            }
            metrics_rows.append(row)

            if not details.empty:
                negative = details.loc[details["silhouette"] < 0].copy()
                if not negative.empty:
                    negative["split"] = split
                    negative["vectorization"] = vectorization
                    negative["algorithm"] = algorithm
                    negative["k"] = int(k)
                    negative["seed"] = int(seed)
                    negative_rows.append(negative)

    metrics_frame = pd.DataFrame(metrics_rows)
    negative_frame = (
        pd.concat(negative_rows, ignore_index=True)
        if negative_rows else pd.DataFrame(
            columns=[
                "listing_id", "cluster_id", "a_i", "b_i", "silhouette",
                "nearest_other_cluster", "split", "vectorization", "algorithm", "k", "seed"
            ]
        )
    )
    return metrics_frame, negative_frame


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate cluster labels using cosine Compactness, Separation and Silhouette."
    )
    parser.add_argument("--tfidf-matrix", default="artifacts/vectors/X_tfidf.npz")
    parser.add_argument("--tfidf-mapping", default="artifacts/vectors/vector_index.csv")
    parser.add_argument("--word2vec-matrix", default="artifacts/vectors/X_word2vec.npy")
    parser.add_argument("--word2vec-mapping", default="artifacts/vectors/word2vec_mapping.csv")
    parser.add_argument("--phobert-matrix", default="artifacts/vectors/X_phobert.npy")
    parser.add_argument("--phobert-mapping", default="artifacts/vectors/phobert_mapping.csv")
    parser.add_argument("--splits", default="data/processed/splits.csv")
    parser.add_argument("--labels-file", default="artifacts/clustering/clustering_labels_all.csv")
    parser.add_argument("--output-dir", default="artifacts/evaluation")
    parser.add_argument("--vectorizations", default="tfidf,word2vec,phobert")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument(
        "--dev-comparison",
        default=None,
        help="Required for test: experiment_comparison.csv produced from Dev.",
    )
    parser.add_argument("--working-memory", type=int, default=256)
    parser.add_argument("--no-common-only", action="store_true")
    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args()
    if args.split == "test":
        if not args.allow_test:
            raise PermissionError(
                "Không mở Test để chọn mô hình. Nếu đã khóa cấu hình trên Dev, "
                "chạy lại với --allow-test và --dev-comparison."
            )
        if not args.dev_comparison:
            raise ValueError("Test evaluation cần --dev-comparison để lấy K đã chọn trên Dev.")

    specs = make_default_specs(
        args.tfidf_matrix, args.tfidf_mapping,
        args.word2vec_matrix, args.word2vec_mapping,
        args.phobert_matrix, args.phobert_mapping,
    )
    vectorizations = _parse_csv_list(args.vectorizations)
    aligned, coverage, _ = load_aligned_vectors(
        specs,
        Path(args.splits),
        vectorizations=vectorizations,
        common_only=not args.no_common_only,
    )

    labels_path = Path(args.labels_file)
    if not labels_path.exists():
        raise FileNotFoundError(f"Không tìm thấy cluster labels: {labels_path}")
    labels_frame = pd.read_csv(labels_path, dtype={"listing_id": str})
    if args.split == "test":
        dev_comparison = pd.read_csv(args.dev_comparison)
        best = best_k_by_experiment(dev_comparison)
        if best.empty:
            raise ValueError("Không tìm thấy K hợp lệ đã chọn trên Dev.")
        best_keys = best[["vectorization", "algorithm", "k"]].drop_duplicates()
        labels_frame = labels_frame.merge(
            best_keys.assign(_keep=True),
            on=["vectorization", "algorithm", "k"],
            how="inner",
            validate="many_to_one",
        ).drop(columns=["_keep"])
        # The main comparison table in section 3.2.4 uses seed 0;
        # other random seeds may be reported separately in the appendix.
        if "seed" in labels_frame.columns:
            labels_frame = labels_frame.loc[
                pd.to_numeric(labels_frame["seed"], errors="coerce").eq(0)
            ].copy()

    metrics, negative = evaluate_labels(
        aligned,
        labels_frame,
        split=args.split,
        working_memory=args.working_memory,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(output_dir / "evaluation_vector_coverage.csv", index=False, encoding="utf-8-sig")

    suffix = "" if args.split == "dev" else "_test"
    metrics_path = output_dir / f"clustering_metrics{suffix}.csv"
    negative_path = output_dir / f"negative_silhouette_cases{suffix}.csv"
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    negative.to_csv(negative_path, index=False, encoding="utf-8-sig")

    if args.split == "dev":
        comparison = aggregate_experiment_results(metrics)
        comparison.to_csv(
            output_dir / "experiment_comparison.csv", index=False, encoding="utf-8-sig"
        )
        selection = select_candidate_configuration(comparison)
        with (output_dir / "selected_configuration.json").open("w", encoding="utf-8") as file:
            json.dump(selection, file, ensure_ascii=False, indent=2)
        if not comparison.empty:
            comparison.to_csv(
                output_dir / "selection_candidates.csv", index=False, encoding="utf-8-sig"
            )

    LOGGER.info("Metrics saved: %s", metrics_path)
    LOGGER.info("Negative silhouette cases saved: %s", negative_path)


if __name__ == "__main__":
    main()
