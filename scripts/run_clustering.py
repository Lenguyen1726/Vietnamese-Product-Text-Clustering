from __future__ import annotations

import argparse
import importlib
import inspect
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering import agglomerative
from src.utils.experiment_io import load_aligned_vectors, make_default_specs

LOGGER = logging.getLogger("run_clustering")

ALGORITHM_MODULES = {
    "kmeans": "src.clustering.kmeans",
    "agglomerative": "src.clustering.agglomerative",
    "kmedoids": "src.clustering.kmedoids",
}
RANDOM_ALGORITHMS = {"kmeans", "kmedoids"}


def _parse_csv_list(value: str, cast=str):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def _factorize_labels(labels, expected_length: int) -> np.ndarray:
    values = np.asarray(labels).reshape(-1)
    if len(values) != expected_length:
        raise ValueError(
            f"Thuật toán trả {len(values)} labels nhưng cần {expected_length}."
        )
    if pd.isna(values).any():
        raise ValueError("Cluster labels chứa giá trị rỗng.")
    factorized, _ = pd.factorize(values, sort=True)
    return factorized.astype(int)


def _load_external_fit_predict(algorithm: str):
    module_name = ALGORITHM_MODULES[algorithm]
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Chưa import được {module_name}. Thành viên phụ trách cần push module "
            f"và cung cấp hàm fit_predict(X, n_clusters, random_state=0)."
        ) from exc

    function = getattr(module, "fit_predict", None)
    if not callable(function):
        raise AttributeError(
            f"{module_name} phải cung cấp hàm công khai "
            "fit_predict(X, n_clusters, random_state=0) -> labels."
        )
    return function


def _call_external_fit_predict(function, X, k: int, seed: int, algorithm: str):
    parameters = inspect.signature(function).parameters
    kwargs = {}
    if "n_clusters" in parameters:
        kwargs["n_clusters"] = k
    elif "k" in parameters:
        kwargs["k"] = k
    else:
        raise TypeError("fit_predict phải nhận tham số n_clusters hoặc k.")
    if "random_state" in parameters:
        kwargs["random_state"] = seed
    elif "seed" in parameters:
        kwargs["seed"] = seed
    if algorithm == "kmedoids" and "metric" in parameters:
        kwargs["metric"] = "cosine"
    result = function(X, **kwargs)
    # Allow (labels, fitted_model) as a future-compatible return format.
    if isinstance(result, tuple):
        result = result[0]
    return _factorize_labels(result, X.shape[0])


def _centroid_predict(X_train, train_labels, X_new):
    labels = np.asarray(train_labels)
    cluster_ids = np.unique(labels)
    centroids = []
    for cluster_id in cluster_ids:
        members = X_train[labels == cluster_id]
        centroid = np.asarray(members.mean(axis=0)).reshape(-1)
        centroids.append(centroid)
    centroid_matrix = np.vstack(centroids)
    distances = pairwise_distances(X_new, centroid_matrix, metric="euclidean")
    return cluster_ids[np.argmin(distances, axis=1)]


def _medoid_indices(X_train, train_labels, batch_size: int = 512):
    labels = np.asarray(train_labels)
    medoid_rows = []
    cluster_ids = np.unique(labels)
    for cluster_id in cluster_ids:
        global_indices = np.flatnonzero(labels == cluster_id)
        cluster_X = X_train[global_indices]
        n = len(global_indices)
        if n == 1:
            medoid_rows.append(global_indices[0])
            continue
        distance_sums = np.zeros(n, dtype=np.float64)
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            distances = pairwise_distances(
                cluster_X[start:stop], cluster_X, metric="cosine"
            )
            distance_sums[start:stop] = distances.sum(axis=1)
        medoid_rows.append(global_indices[int(np.argmin(distance_sums))])
    return cluster_ids, np.asarray(medoid_rows, dtype=int)


def _medoid_predict(X_train, train_labels, X_new):
    cluster_ids, medoid_rows = _medoid_indices(X_train, train_labels)
    medoid_vectors = X_train[medoid_rows]
    distances = pairwise_distances(X_new, medoid_vectors, metric="cosine")
    return cluster_ids[np.argmin(distances, axis=1)]


def _predict_dev(algorithm, X_train, train_labels, X_new):
    if X_new.shape[0] == 0:
        return np.asarray([], dtype=int)
    if algorithm == "agglomerative":
        return agglomerative.predict(X_new, X_train, train_labels, metric="cosine")
    if algorithm == "kmeans":
        return _centroid_predict(X_train, train_labels, X_new)
    if algorithm == "kmedoids":
        return _medoid_predict(X_train, train_labels, X_new)
    raise ValueError(f"Thuật toán không hỗ trợ: {algorithm}")


def _fit_train(algorithm, X_train, k, seed, max_distance_matrix_gb):
    if algorithm == "agglomerative":
        return agglomerative.fit_predict(
            X_train,
            n_clusters=int(k),
            metric="cosine",
            linkage="average",
            max_distance_matrix_gb=max_distance_matrix_gb,
        )
    function = _load_external_fit_predict(algorithm)
    return _call_external_fit_predict(function, X_train, int(k), int(seed), algorithm)


def run_experiments(
    aligned_vectors,
    output_dir: Path,
    k_values: Sequence[int],
    seeds: Sequence[int],
    algorithms: Sequence[str],
    include_test: bool = False,
    max_distance_matrix_gb: float = 4.0,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_records: List[dict] = []
    run_records: List[dict] = []

    for vectorization, (X, meta) in aligned_vectors.items():
        split_values = meta["split"].astype(str).str.lower().to_numpy()
        train_indices = np.flatnonzero(split_values == "train")
        dev_indices = np.flatnonzero(split_values == "dev")
        test_indices = np.flatnonzero(split_values == "test")
        if len(train_indices) < 3:
            raise ValueError(f"{vectorization}: cần ít nhất 3 vector train.")
        if len(dev_indices) == 0:
            raise ValueError(f"{vectorization}: không có vector dev.")

        X_train = X[train_indices]
        X_dev = X[dev_indices]
        X_test = X[test_indices] if include_test else None
        train_meta = meta.iloc[train_indices].reset_index(drop=True)
        dev_meta = meta.iloc[dev_indices].reset_index(drop=True)
        test_meta = meta.iloc[test_indices].reset_index(drop=True) if include_test else None

        for algorithm in algorithms:
            algorithm_seeds = [0] if algorithm == "agglomerative" else list(seeds)
            for k in k_values:
                if k < 2 or k >= X_train.shape[0]:
                    run_records.append({
                        "vectorization": vectorization,
                        "algorithm": algorithm,
                        "k": int(k),
                        "seed": 0,
                        "status": "skipped",
                        "error": f"K phải từ 2 đến n_train-1; n_train={X_train.shape[0]}",
                    })
                    continue

                for seed in algorithm_seeds:
                    started = time.perf_counter()
                    try:
                        train_labels = _fit_train(
                            algorithm, X_train, int(k), int(seed), max_distance_matrix_gb
                        )
                        dev_labels = _predict_dev(
                            algorithm, X_train, train_labels, X_dev
                        )
                        if len(np.unique(train_labels)) != k:
                            raise ValueError("Số cụm Train thực tế khác K.")
                        run_id = f"{vectorization}_{algorithm}_k{k}_seed{seed}"
                        for split_name, split_meta, split_labels in (
                            ("train", train_meta, train_labels),
                            ("dev", dev_meta, dev_labels),
                        ):
                            for listing_id, cluster_id in zip(
                                split_meta["listing_id"].astype(str), split_labels
                            ):
                                all_records.append({
                                    "run_id": run_id,
                                    "listing_id": listing_id,
                                    "split": split_name,
                                    "vectorization": vectorization,
                                    "algorithm": algorithm,
                                    "k": int(k),
                                    "seed": int(seed),
                                    "cluster_id": int(cluster_id),
                                })

                        if include_test and X_test is not None and len(test_indices):
                            test_labels = _predict_dev(
                                algorithm, X_train, train_labels, X_test
                            )
                            for listing_id, cluster_id in zip(
                                test_meta["listing_id"].astype(str), test_labels
                            ):
                                all_records.append({
                                    "run_id": run_id,
                                    "listing_id": listing_id,
                                    "split": "test",
                                    "vectorization": vectorization,
                                    "algorithm": algorithm,
                                    "k": int(k),
                                    "seed": int(seed),
                                    "cluster_id": int(cluster_id),
                                })

                        run_records.append({
                            "run_id": run_id,
                            "vectorization": vectorization,
                            "algorithm": algorithm,
                            "k": int(k),
                            "seed": int(seed),
                            "n_train": int(len(train_labels)),
                            "n_dev": int(len(dev_labels)),
                            "n_train_clusters": int(len(np.unique(train_labels))),
                            "elapsed_seconds": float(time.perf_counter() - started),
                            "status": "ok",
                            "error": "",
                        })
                        LOGGER.info(
                            "OK %s | %s | K=%d | seed=%d",
                            vectorization, algorithm, k, seed
                        )
                    except Exception as exc:
                        LOGGER.exception(
                            "Failed %s | %s | K=%d | seed=%d",
                            vectorization, algorithm, k, seed
                        )
                        run_records.append({
                            "vectorization": vectorization,
                            "algorithm": algorithm,
                            "k": int(k),
                            "seed": int(seed),
                            "elapsed_seconds": float(time.perf_counter() - started),
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                        })

    labels_frame = pd.DataFrame(all_records)
    runs_frame = pd.DataFrame(run_records)
    if not labels_frame.empty:
        labels_frame.to_csv(
            output_dir / "clustering_labels_all.csv", index=False, encoding="utf-8-sig"
        )
        for algorithm in sorted(labels_frame["algorithm"].unique()):
            subset = labels_frame.loc[labels_frame["algorithm"] == algorithm]
            subset.to_csv(
                output_dir / f"{algorithm}_labels.csv",
                index=False,
                encoding="utf-8-sig",
            )
    runs_frame.to_csv(
        output_dir / "clustering_run_log.csv", index=False, encoding="utf-8-sig"
    )
    return labels_frame, runs_frame


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run K-Means, Agglomerative and K-Medoids on the same vector IDs."
    )
    parser.add_argument("--tfidf-matrix", default="artifacts/vectors/X_tfidf.npz")
    parser.add_argument("--tfidf-mapping", default="artifacts/vectors/vector_index.csv")
    parser.add_argument("--word2vec-matrix", default="artifacts/vectors/X_word2vec.npy")
    parser.add_argument("--word2vec-mapping", default="artifacts/vectors/word2vec_mapping.csv")
    parser.add_argument("--phobert-matrix", default="artifacts/vectors/X_phobert.npy")
    parser.add_argument("--phobert-mapping", default="artifacts/vectors/phobert_mapping.csv")
    parser.add_argument("--splits", default="data/processed/splits.csv")
    parser.add_argument("--output-dir", default="artifacts/clustering")
    parser.add_argument("--vectorizations", default="tfidf,word2vec,phobert")
    parser.add_argument("--algorithms", default="kmeans,agglomerative,kmedoids")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=10)
    parser.add_argument("--k-values", default=None, help="Optional explicit list, e.g. 2,3,4,5.")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--max-distance-matrix-gb", type=float, default=4.0)
    parser.add_argument("--no-common-only", action="store_true")
    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args()
    specs = make_default_specs(
        args.tfidf_matrix, args.tfidf_mapping,
        args.word2vec_matrix, args.word2vec_mapping,
        args.phobert_matrix, args.phobert_mapping,
    )
    vectorizations = _parse_csv_list(args.vectorizations)
    algorithms = _parse_csv_list(args.algorithms)
    allowed_algorithms = set(ALGORITHM_MODULES)
    invalid = sorted(set(algorithms) - allowed_algorithms)
    if invalid:
        raise ValueError(f"Thuật toán không hợp lệ: {invalid}. Chọn {sorted(allowed_algorithms)}.")
    k_values = (
        _parse_csv_list(args.k_values, int)
        if args.k_values
        else list(range(args.k_min, args.k_max + 1))
    )
    seeds = _parse_csv_list(args.seeds, int)
    aligned, coverage, common_ids = load_aligned_vectors(
        specs,
        Path(args.splits),
        vectorizations=vectorizations,
        common_only=not args.no_common_only,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(output_dir / "vector_coverage.csv", index=False, encoding="utf-8-sig")

    labels, runs = run_experiments(
        aligned_vectors=aligned,
        output_dir=output_dir,
        k_values=k_values,
        seeds=seeds,
        algorithms=algorithms,
        include_test=args.include_test,
        max_distance_matrix_gb=args.max_distance_matrix_gb,
    )
    manifest = {
        "vectorizations": vectorizations,
        "algorithms": algorithms,
        "k_values": k_values,
        "random_seeds": seeds,
        "agglomerative_seeds": [0],
        "common_only": not args.no_common_only,
        "n_common_ids": len(common_ids) if common_ids is not None else None,
        "include_test": bool(args.include_test),
        "normalization": "L2 per row",
        "agglomerative": {"linkage": "average", "metric": "cosine"},
        "dev_assignment": {
            "kmeans": "nearest train centroid by Euclidean distance",
            "agglomerative": "minimum average cosine distance to train cluster members",
            "kmedoids": "nearest train medoid by cosine distance",
        },
    }
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
    if labels.empty:
        raise RuntimeError(
            "Không có cấu hình nào chạy thành công. Xem clustering_run_log.csv để biết lỗi."
        )
    LOGGER.info("Completed. Successful runs: %d", int((runs["status"] == "ok").sum()))
    if not runs["status"].eq("ok").all():
        raise RuntimeError("Có lượt thực nghiệm thất bại hoặc bị bỏ qua; xem clustering_run_log.csv.")


if __name__ == "__main__":
    main()
