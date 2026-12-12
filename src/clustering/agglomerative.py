from __future__ import annotations

import inspect
import warnings
from typing import Optional

import numpy as np
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize


def _validate_matrix(X, name: str = "X"):
    if getattr(X, "ndim", None) != 2:
        raise ValueError(f"{name} phải là ma trận 2 chiều.")
    if X.shape[0] < 2:
        raise ValueError(f"{name} cần ít nhất 2 mẫu.")
    if sparse.issparse(X):
        if X.data.size and not np.isfinite(X.data).all():
            raise ValueError(f"{name} chứa NaN/Inf.")
        norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    else:
        array = np.asarray(X)
        if not np.isfinite(array).all():
            raise ValueError(f"{name} chứa NaN/Inf.")
        norms = np.linalg.norm(array, axis=1)
    if np.any(norms <= 0):
        bad = np.flatnonzero(norms <= 0)[:10].tolist()
        raise ValueError(f"{name} có vector rỗng/bằng 0 tại các hàng: {bad}")
    return normalize(X, norm="l2", axis=1, copy=True)


def fit_predict(
    X,
    n_clusters: int,
    metric: str = "cosine",
    linkage: str = "average",
    max_distance_matrix_gb: float = 4.0,
    n_jobs: Optional[int] = None,
) -> np.ndarray:
    """
    Fit Agglomerative Clustering with average linkage and cosine distance.

    scikit-learn's implementation requires a dense precomputed distance matrix
    for average-linkage cosine clustering. The memory estimate is checked before
    allocating the matrix to prevent an accidental out-of-memory crash.
    """
    if metric != "cosine":
        raise ValueError("Đồ án quy định Agglomerative dùng cosine distance.")
    if linkage != "average":
        raise ValueError("Đồ án quy định Agglomerative dùng Average Linkage.")
    if not isinstance(n_clusters, int) or n_clusters < 2:
        raise ValueError("n_clusters phải là số nguyên >= 2.")

    X_norm = _validate_matrix(X)
    n_samples = X_norm.shape[0]
    if n_clusters >= n_samples:
        raise ValueError(
            f"n_clusters={n_clusters} phải nhỏ hơn số mẫu train={n_samples}."
        )

    estimated_gb = (n_samples * n_samples * np.dtype(np.float64).itemsize) / (1024 ** 3)
    if estimated_gb > float(max_distance_matrix_gb):
        raise MemoryError(
            f"Ma trận cosine distance dự kiến cần khoảng {estimated_gb:.2f} GB, "
            f"vượt giới hạn {max_distance_matrix_gb:.2f} GB. "
            "Không tự ý giảm mẫu; hãy thống nhất ngân sách mẫu chung cho cả 9 tổ hợp "
            "hoặc tăng giới hạn khi máy đủ RAM."
        )

    distance_matrix = pairwise_distances(
        X_norm, metric="cosine", n_jobs=n_jobs
    ).astype(np.float64, copy=False)
    distance_matrix = np.nan_to_num(distance_matrix, nan=1.0, posinf=1.0, neginf=1.0)
    np.clip(distance_matrix, 0.0, 2.0, out=distance_matrix)
    np.fill_diagonal(distance_matrix, 0.0)

    params = inspect.signature(AgglomerativeClustering).parameters
    kwargs = {
        "n_clusters": n_clusters,
        "linkage": "average",
    }
    if "metric" in params:
        kwargs["metric"] = "precomputed"
    else:  # compatibility with older scikit-learn versions
        kwargs["affinity"] = "precomputed"

    estimator = AgglomerativeClustering(**kwargs)
    labels = estimator.fit_predict(distance_matrix).astype(int)
    if len(np.unique(labels)) < 2:
        warnings.warn("Agglomerative tạo ít hơn 2 cụm; cần kiểm tra dữ liệu/K.", RuntimeWarning)
    return labels


def predict(
    X_new,
    X_train,
    train_labels,
    batch_size: int = 512,
    metric: str = "cosine",
) -> np.ndarray:
    """
    Assign unseen rows to the cluster with the smallest average cosine distance
    to its TRAIN members. This is the out-of-sample rule specified for
    Agglomerative in the project outline (section 3.3.1).
    """
    if metric != "cosine":
        raise ValueError("Quy tắc gán mẫu mới của Agglomerative dùng cosine distance.")
    y_train = np.asarray(train_labels)
    if X_train.shape[0] != len(y_train):
        raise ValueError("X_train và train_labels không cùng số dòng.")
    if X_new.shape[1] != X_train.shape[1]:
        raise ValueError("X_new và X_train không cùng số chiều.")
    if len(np.unique(y_train)) < 2:
        raise ValueError("Cần ít nhất 2 cụm train để gán mẫu mới.")
    if sparse.issparse(X_train):
        if X_train.data.size and not np.isfinite(X_train.data).all():
            raise ValueError("X_train chứa NaN/Inf.")
    elif not np.isfinite(np.asarray(X_train)).all():
        raise ValueError("X_train chứa NaN/Inf.")
    if sparse.issparse(X_new):
        if X_new.data.size and not np.isfinite(X_new.data).all():
            raise ValueError("X_new chứa NaN/Inf.")
    elif not np.isfinite(np.asarray(X_new)).all():
        raise ValueError("X_new chứa NaN/Inf.")

    X_train_norm = normalize(X_train, norm="l2", axis=1, copy=True)
    X_new_norm = normalize(X_new, norm="l2", axis=1, copy=True)
    unique_labels = np.unique(y_train)
    cluster_masks = {label: (y_train == label) for label in unique_labels}

    predictions = np.empty(X_new_norm.shape[0], dtype=y_train.dtype)
    for start in range(0, X_new_norm.shape[0], int(batch_size)):
        stop = min(start + int(batch_size), X_new_norm.shape[0])
        distances = pairwise_distances(
            X_new_norm[start:stop], X_train_norm, metric="cosine"
        )
        mean_distances = np.column_stack([
            distances[:, cluster_masks[label]].mean(axis=1)
            for label in unique_labels
        ])
        predictions[start:stop] = unique_labels[np.argmin(mean_distances, axis=1)]
    return predictions


class AgglomerativeCosine:
    """Small estimator-style wrapper for easier integration with other modules."""

    def __init__(self, n_clusters: int, max_distance_matrix_gb: float = 4.0):
        self.n_clusters = int(n_clusters)
        self.max_distance_matrix_gb = float(max_distance_matrix_gb)
        self.labels_ = None
        self.X_train_ = None

    def fit(self, X):
        self.X_train_ = normalize(X, norm="l2", axis=1, copy=True)
        self.labels_ = fit_predict(
            self.X_train_,
            n_clusters=self.n_clusters,
            max_distance_matrix_gb=self.max_distance_matrix_gb,
        )
        return self

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_

    def predict(self, X):
        if self.labels_ is None or self.X_train_ is None:
            raise RuntimeError("Cần gọi fit() trước predict().")
        return predict(X, self.X_train_, self.labels_)
