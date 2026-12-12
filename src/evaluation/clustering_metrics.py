from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances_chunked
from sklearn.preprocessing import normalize


def compute_clustering_metrics(
    X,
    labels: Sequence,
    ids: Optional[Sequence] = None,
    working_memory: int = 256,
    return_samples: bool = False,
):
    """
    Compute cosine Compactness, Separation and Silhouette without storing the
    full N x N distance matrix. Distances are processed in row chunks.

    Definitions follow the project outline:
      a(i): mean cosine distance to other points in the same cluster;
      b(i): minimum mean cosine distance to another cluster;
      s(i): (b(i)-a(i))/max(a(i), b(i)).
    Singleton points receive silhouette 0. Singleton clusters are excluded
    from the Compactness average.
    """
    y = np.asarray(labels)
    n_samples = len(y)
    if getattr(X, "ndim", None) != 2 or X.shape[0] != n_samples:
        raise ValueError("X phải là ma trận 2 chiều và có số dòng bằng labels.")
    if ids is None:
        ids = np.arange(n_samples)
    ids = np.asarray(ids)
    if len(ids) != n_samples:
        raise ValueError("ids phải có cùng độ dài với labels.")
    if n_samples == 0:
        raise ValueError("Không có mẫu để đánh giá.")

    unique_labels, inverse = np.unique(y, return_inverse=True)
    n_clusters = len(unique_labels)
    counts = np.bincount(inverse, minlength=n_clusters)
    singleton_cluster_count = int(np.sum(counts == 1))
    singleton_sample_count = singleton_cluster_count

    base = {
        "n_samples": int(n_samples),
        "n_clusters": int(n_clusters),
        "n_singleton_clusters": singleton_cluster_count,
        "n_singleton_samples": singleton_sample_count,
        "min_cluster_size": int(counts.min()),
        "median_cluster_size": float(np.median(counts)),
        "max_cluster_size": int(counts.max()),
        "compactness_cosine": np.nan,
        "separation_cosine": np.nan,
        "silhouette_cosine": np.nan,
        "n_negative_silhouette": 0,
        "negative_silhouette_rate": np.nan,
        "status": "ok",
        "status_detail": "",
    }

    if n_clusters < 2:
        base["status"] = "invalid"
        base["status_detail"] = "Silhouette cần ít nhất 2 cụm."
        return (base, pd.DataFrame()) if return_samples else base
    if n_clusters >= n_samples:
        base["status"] = "invalid"
        base["status_detail"] = "Số cụm phải nhỏ hơn số mẫu."
        return (base, pd.DataFrame()) if return_samples else base

    if hasattr(X, "tocsr"):
        if X.data.size and not np.isfinite(X.data).all():
            raise ValueError("X chứa NaN/Inf.")
        row_norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    else:
        X_array = np.asarray(X)
        if not np.isfinite(X_array).all():
            raise ValueError("X chứa NaN/Inf.")
        row_norms = np.linalg.norm(X_array, axis=1)
    if np.any(row_norms <= 0):
        bad_rows = np.flatnonzero(row_norms <= 0)[:10].tolist()
        raise ValueError(f"X có vector rỗng/bằng 0 tại các hàng: {bad_rows}")
    X_norm = normalize(X, norm="l2", axis=1, copy=True)

    compactness_values = []
    separation_values = []
    silhouette_values = np.zeros(n_samples, dtype=np.float64)
    a_values = np.full(n_samples, np.nan, dtype=np.float64)
    b_values = np.full(n_samples, np.nan, dtype=np.float64)
    nearest_other_cluster = np.full(n_samples, None, dtype=object)

    masks = [inverse == cluster_index for cluster_index in range(n_clusters)]

    start_row = 0
    for distance_chunk in pairwise_distances_chunked(
        X_norm,
        metric="cosine",
        working_memory=int(working_memory),
    ):
        chunk_rows = distance_chunk.shape[0]
        for local_row in range(chunk_rows):
            global_row = start_row + local_row
            own_cluster = inverse[global_row]
            row_distances = distance_chunk[local_row]

            own_count = counts[own_cluster]
            if own_count > 1:
                own_sum = float(row_distances[masks[own_cluster]].sum())
                a_i = own_sum / float(own_count - 1)
                a_values[global_row] = a_i
                compactness_values.append(a_i)
            else:
                a_i = np.nan

            other_means = []
            other_ids = []
            for cluster_index, mask in enumerate(masks):
                if cluster_index == own_cluster:
                    continue
                mean_distance = float(row_distances[mask].mean())
                other_means.append(mean_distance)
                other_ids.append(unique_labels[cluster_index])

            if other_means:
                best_position = int(np.argmin(other_means))
                b_i = other_means[best_position]
                b_values[global_row] = b_i
                nearest_other_cluster[global_row] = other_ids[best_position]
                separation_values.append(b_i)
            else:
                b_i = np.nan

            if own_count == 1 or not np.isfinite(a_i) or not np.isfinite(b_i):
                silhouette_values[global_row] = 0.0
            else:
                denominator = max(a_i, b_i)
                silhouette_values[global_row] = (
                    (b_i - a_i) / denominator if denominator > 0 else 0.0
                )
        start_row += chunk_rows

    if compactness_values:
        base["compactness_cosine"] = float(np.mean(compactness_values))
    if separation_values:
        base["separation_cosine"] = float(np.mean(separation_values))
    base["silhouette_cosine"] = float(np.mean(silhouette_values))
    negative_mask = silhouette_values < 0
    base["n_negative_silhouette"] = int(negative_mask.sum())
    base["negative_silhouette_rate"] = float(negative_mask.mean())

    if return_samples:
        details = pd.DataFrame({
            "listing_id": ids.astype(str),
            "cluster_id": y,
            "a_i": a_values,
            "b_i": b_values,
            "silhouette": silhouette_values,
            "nearest_other_cluster": nearest_other_cluster,
        })
        return base, details
    return base


# Compatibility alias for callers who prefer a shorter function name.
compute_metrics = compute_clustering_metrics
