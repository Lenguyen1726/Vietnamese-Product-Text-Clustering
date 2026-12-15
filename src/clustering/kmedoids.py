#Owner: TV4 – Ngọc Minh.

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, issparse
from sklearn.metrics import pairwise_distances


class KMedoids:

    def __init__(
        self,
        n_clusters: int = 3,
        metric: str = "cosine",
        max_iter: int = 100,
        random_state: int | None = 0,
    ):
        self.n_clusters = n_clusters
        self.metric = metric
        self.max_iter = max_iter
        self.random_state = random_state

        self.medoid_indices_ = None
        self.medoid_vectors_ = None
        self.labels_ = None
        self.inertia_ = None

        if (
            isinstance(n_clusters, (bool, np.bool_))
            or not isinstance(n_clusters, (int, np.integer))
        ):
            raise ValueError("n_clusters must be an integer.")
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least 2.")

        if (
            isinstance(max_iter, (bool, np.bool_))
            or not isinstance(max_iter, (int, np.integer))
            or max_iter <= 0
        ):
            raise ValueError("max_iter must be a positive integer.")

        if metric != "cosine":
            raise ValueError("Only cosine distance is supported.")

        if (
            isinstance(random_state, (bool, np.bool_))
            or (
                random_state is not None
                and not isinstance(random_state, (int, np.integer))
            )
        ):
            raise ValueError("random_state must be an integer or None.")
        if random_state is not None and random_state < 0:
            raise ValueError("random_state must be non-negative.")

    def _prepare_data(self, X, check_n_clusters: bool = True):
        if issparse(X):
            X = csr_matrix(X, dtype=float)
            if X.ndim != 2:
                raise ValueError("X must be a 2D matrix.")
            if X.shape[0] == 0 or X.shape[1] == 0:
                raise ValueError("X must not be empty.")
            valid = np.isfinite(X.data).all()
            row_norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
        else:
            X = np.asarray(X, dtype=float)
            if X.ndim != 2:
                raise ValueError("X must be a 2D matrix.")
            if X.shape[0] == 0 or X.shape[1] == 0:
                raise ValueError("X must not be empty.")
            valid = np.isfinite(X).all()
            row_norms = np.linalg.norm(X, axis=1)

        if not valid:
            raise ValueError("X contains NaN or infinite values.")

        zero_rows = np.where(row_norms <= 1e-12)[0]
        if len(zero_rows) > 0:
            raise ValueError(
                f"X contains zero vectors at rows: {zero_rows[:10].tolist()}."
            )

        if check_n_clusters and self.n_clusters >= X.shape[0]:
            raise ValueError(
                "n_clusters must be smaller than the number of samples."
            )

        return X

    def _calculate_distance(self, X) -> np.ndarray:
        distance_matrix = pairwise_distances(X, metric=self.metric).astype(
            np.float64, copy=False
        )
        if not np.isfinite(distance_matrix).all():
            raise ValueError(
                "Distance matrix contains NaN or infinite values."
            )
        np.clip(distance_matrix, 0.0, 2.0, out=distance_matrix)
        np.fill_diagonal(distance_matrix, 0.0)
        return distance_matrix

    def _initialize_medoids(self, distance_matrix: np.ndarray, rng) -> list[int]:
        n_samples = distance_matrix.shape[0]
        first_medoid = int(rng.integers(n_samples))
        medoids = [first_medoid]
        nearest_distance = distance_matrix[:, first_medoid].copy()

        while len(medoids) < self.n_clusters:
            best_candidate = None
            best_cost = float("inf")
            medoid_set = set(medoids)

            for candidate in range(n_samples):
                if candidate in medoid_set:
                    continue
                cost = np.minimum(
                    nearest_distance, distance_matrix[:, candidate]
                ).sum()
                if cost < best_cost:
                    best_cost = cost
                    best_candidate = candidate

            medoids.append(best_candidate)
            nearest_distance = np.minimum(
                nearest_distance, distance_matrix[:, best_candidate]
            )

        return medoids

    def _assign_clusters(
        self, distance_matrix: np.ndarray, medoids: list[int]
    ) -> np.ndarray:
        distances = distance_matrix[:, medoids]
        return np.argmin(distances, axis=1).astype(int)

    def _update_medoids(
        self, distance_matrix: np.ndarray, medoids: list[int]
    ) -> list[int]:
        n_samples = distance_matrix.shape[0]
        medoids = list(medoids)

        for _ in range(self.max_iter):
            medoid_dists = distance_matrix[:, medoids]
            sorted_idx = np.argsort(medoid_dists, axis=1)
            nearest_pos = sorted_idx[:, 0]
            d1 = medoid_dists[np.arange(n_samples), nearest_pos]
            d2 = medoid_dists[np.arange(n_samples), sorted_idx[:, 1]]

            current_cost = d1.sum()
            best_cost = current_cost
            best_swap = None

            medoid_set = set(medoids)
            candidates = [c for c in range(n_samples) if c not in medoid_set]

            for position in range(self.n_clusters):
                dist_without_pos = np.where(nearest_pos == position, d2, d1)
                for candidate in candidates:
                    new_cost = np.minimum(
                        dist_without_pos, distance_matrix[:, candidate]
                    ).sum()
                    if new_cost < best_cost - 1e-10:
                        best_cost = new_cost
                        best_swap = (position, candidate)

            if best_swap is None:
                break

            pos, cand = best_swap
            medoids[pos] = cand

        return medoids

    def fit(self, X):
        X = self._prepare_data(X, check_n_clusters=True)
        rng = np.random.default_rng(self.random_state)
        distance_matrix = self._calculate_distance(X)

        medoids = self._initialize_medoids(distance_matrix, rng)
        medoids = self._update_medoids(distance_matrix, medoids)

        self.medoid_indices_ = np.asarray(medoids, dtype=int)
        self.medoid_vectors_ = X[self.medoid_indices_]
        self.labels_ = self._assign_clusters(distance_matrix, medoids)
        self.inertia_ = float(distance_matrix[:, medoids].min(axis=1).sum())
        return self

    def predict(self, X) -> np.ndarray:
        if self.medoid_vectors_ is None:
            raise ValueError("Model has not been fitted.")

        X = self._prepare_data(X, check_n_clusters=False)
        distances = pairwise_distances(
            X, self.medoid_vectors_, metric=self.metric
        )
        if not np.isfinite(distances).all():
            raise ValueError(
                "Prediction distance contains NaN or infinite values."
            )
        return np.argmin(distances, axis=1).astype(int)

    def fit_predict(self, X) -> np.ndarray:
        self.fit(X)
        return self.labels_


def fit_predict(
    X,
    n_clusters: int,
    random_state: int = 0,
    metric: str = "cosine",
    max_iter: int = 100,
) -> np.ndarray:
    """Public entrypoint called by scripts/run_clustering.py."""
    model = KMedoids(
        n_clusters=n_clusters,
        metric=metric,
        max_iter=max_iter,
        random_state=random_state,
    )
    return model.fit_predict(X)
