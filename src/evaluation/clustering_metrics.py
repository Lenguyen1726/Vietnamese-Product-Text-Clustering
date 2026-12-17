"""TV3. Chỉ số nội tại theo đề cương 3.2.1, dùng khoảng cách cosine."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import pairwise_distances_chunked


def compute_clustering_metrics(
    X,
    labels: Sequence,
    ids: Sequence | None = None,
    working_memory: int = 256,
    return_samples: bool = False,
):
    """Compute per-point a, b and s. Each sample has equal weight.

    a = mean distance to other members of the same cluster.
    b = smallest mean distance to any other cluster.
    Singleton samples contribute to b, have s=0 and are omitted from mean(a).
    The distance computation is chunked. X may be dense or sparse.
    """
    y = np.asarray(labels)
    if y.ndim != 1 or not len(y) or pd.isna(y).any():
        raise ValueError("Nhãn phải là một dãy một chiều, đầy đủ và khác rỗng.")
    n = len(y)
    if getattr(X, "ndim", None) != 2 or X.shape[0] != n:
        raise ValueError("Số dòng ma trận X phải bằng số nhãn.")
    ids = np.arange(n) if ids is None else np.asarray(ids)
    if ids.shape != (n,) or pd.isna(ids).any() or not pd.Index(ids.astype(str)).is_unique:
        raise ValueError("Cần một ID duy nhất cho mỗi dòng.")
    if int(working_memory) < 1:
        raise ValueError("working_memory phải từ 1 MiB trở lên.")

    if sparse.issparse(X):
        X = X.tocsr().astype(np.float64, copy=False)
        norms = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    else:
        X = np.asarray(X, dtype=np.float64)
        norms = np.einsum("ij,ij->i", X, X)
    bad = np.flatnonzero(~np.isfinite(norms) | (norms <= 0))
    if bad.size:
        raise ValueError(f"Vector bằng 0 hoặc không hữu hạn ở các hàng {bad[:10].tolist()}.")

    unique, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    k = len(unique)
    singletons = int((counts == 1).sum())
    result = {
        "n_samples": n,
        "n_clusters": k,
        "n_singleton_clusters": singletons,
        "n_singleton_samples": singletons,
        "min_cluster_size": int(counts.min()),
        "median_cluster_size": float(np.median(counts)),
        "max_cluster_size": int(counts.max()),
        "compactness_cosine": np.nan,
        "separation_cosine": np.nan,
        "silhouette_cosine": np.nan,
        "n_negative_silhouette": np.nan,
        "negative_silhouette_rate": np.nan,
        "status": "ok",
        "status_detail": "",
    }
    if k < 2 or k >= n:
        result.update(status="invalid", status_detail="Cần ít nhất 2 cụm và ít hơn số mẫu.")
        return (result, pd.DataFrame()) if return_samples else result

    # One membership per sample. Multiplication sums distances to each cluster.
    membership = sparse.csr_matrix((np.ones(n), (inverse, np.arange(n))), shape=(k, n))
    a = np.full(n, np.nan)
    b = np.empty(n)
    nearest = np.empty(n, dtype=int)
    offset = 0
    for distances in pairwise_distances_chunked(
        X, metric="cosine", working_memory=int(working_memory)
    ):
        rows = np.arange(len(distances))
        idx = rows + offset
        own = inverse[idx]
        # A row chunk can be a slice of X, so ensure an exact zero on the diagonal.
        distances[rows, idx] = 0.0
        sums = (membership @ distances.T).T
        size = counts[own]
        mask = size > 1
        a[idx[mask]] = sums[rows[mask], own[mask]] / (size[mask] - 1)
        means = sums / counts
        means[rows, own] = np.inf
        nearest[idx] = means.argmin(axis=1)
        b[idx] = means[rows, nearest[idx]]
        offset += len(rows)

    denominator = np.maximum(a, b)
    s = np.divide(b - a, denominator, out=np.zeros(n), where=denominator > 0)
    result.update(
        compactness_cosine=float(np.nanmean(a)),
        separation_cosine=float(b.mean()),
        silhouette_cosine=float(s.mean()),
        n_negative_silhouette=int((s < 0).sum()),
        negative_silhouette_rate=float((s < 0).mean()),
    )
    if not return_samples:
        return result
    details = pd.DataFrame(
        {
            "listing_id": ids.astype(str),
            "cluster_id": y,
            "a_i": a,
            "b_i": b,
            "silhouette": s,
            "nearest_other_cluster": unique[nearest],
        }
    )
    return result, details


compute_metrics = compute_clustering_metrics
