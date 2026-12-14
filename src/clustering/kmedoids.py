
"""Starter file. Owner: TV4 – Ngọc Minh."""

import numpy as np
from scipy.sparse import issparse, csr_matrix
from sklearn.metrics import pairwise_distances


class KMedoids:

    def __init__(self, n_clusters=3, max_iter=100, random_state=None):

        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state

        self.medoid_indices_ = None
        self.medoid_vectors_ = None
        self.labels_ = None
        self.inertia_ = None

    # 1. Chuan hoa va kiem tra du lieu
    def _prepare_data(self, X):

        if issparse(X):
            X = csr_matrix(X, dtype=float)
            valid = np.isfinite(X.data).all()
        else:
            X = np.asarray(X, dtype=float)
            valid = np.isfinite(X).all()

        if X.ndim != 2:
            raise ValueError("X must be a 2D matrix.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must not be empty.")

        if not valid:
            raise ValueError("X contains invalid values.")

        if self.n_clusters < 1 or self.n_clusters > X.shape[0]:
            raise ValueError("Invalid number of clusters.")

        return X

    # 2. Tinh Cosine Distance
    def _calculate_distance(self, X):

        return pairwise_distances(
            X,
            metric="cosine"
        )

    # 3. Khoi tao Medoids bang BUILD
    def _initialize_medoids(self, distance_matrix, rng):

        n_samples = distance_matrix.shape[0]

        # Chon Medoid dau tien ngau nhien
        first_medoid = rng.integers(n_samples)

        medoids = [first_medoid]

        # Khoang cach gan nhat den Medoids hien tai
        nearest_distance = distance_matrix[:, first_medoid].copy()

        # Tiep tuc chon cac Medoids con lai bang BUILD
        while len(medoids) < self.n_clusters:

            best_candidate = None
            best_cost = float("inf")

            for candidate in range(n_samples):

                if candidate in medoids:
                    continue

                new_distance = np.minimum(
                    nearest_distance,
                    distance_matrix[:, candidate]
                )

                cost = new_distance.sum()

                if cost < best_cost:
                    best_cost = cost
                    best_candidate = candidate

            medoids.append(best_candidate)

            nearest_distance = np.minimum(
                nearest_distance,
                distance_matrix[:, best_candidate]
            )

        return medoids

    # 4. Gan cac diem vao Medoid gan nhat
    def _assign_clusters(self, distance_matrix, medoids):

        distances = distance_matrix[:, medoids]

        labels = np.argmin(distances, axis=1)

        return labels

    # 5. Cap nhat Medoids bang SWAP
    def _update_medoids(self, distance_matrix, medoids):

        n_samples = distance_matrix.shape[0]

        for iteration in range(self.max_iter):

            current_distance = distance_matrix[:, medoids].min(axis=1)

            current_cost = current_distance.sum()

            best_cost = current_cost
            best_medoids = medoids.copy()

            # Thu thay tung Medoid bang diem chua duoc chon
            for position in range(self.n_clusters):

                for candidate in range(n_samples):

                    if candidate in medoids:
                        continue

                    new_medoids = medoids.copy()

                    new_medoids[position] = candidate

                    new_distance = distance_matrix[:, new_medoids].min(axis=1)

                    new_cost = new_distance.sum()

                    if new_cost < best_cost - 1e-10:

                        best_cost = new_cost
                        best_medoids = new_medoids

            # Dung neu khong con phep SWAP tot hon
            if best_cost >= current_cost - 1e-10:
                break

            medoids = best_medoids

        return medoids

    # 6. Huấn luyện mô hình
    def fit(self, X):

        X = self._prepare_data(X)

        # Khoi tao bo sinh so ngau nhien
        rng = np.random.default_rng(self.random_state)

        distance_matrix = self._calculate_distance(X)

        # BUILD
        medoids = self._initialize_medoids(
            distance_matrix,
            rng
        )

        # SWAP
        medoids = self._update_medoids(
            distance_matrix,
            medoids
        )

        # Luu ket qua
        self.medoid_indices_ = np.array(medoids)

        self.medoid_vectors_ = X[self.medoid_indices_]

        self.labels_ = self._assign_clusters(
            distance_matrix,
            medoids
        )

        self.inertia_ = distance_matrix[:, medoids].min(axis=1).sum()

        return self

    # 7. Du doan cum cho du lieu moi
    def predict(self, X):

        if self.medoid_vectors_ is None:
            raise ValueError("Model has not been fitted.")

        X = self._prepare_data(X)

        distances = pairwise_distances(
            X,
            self.medoid_vectors_,
            metric="cosine"
        )

        return np.argmin(distances, axis=1)

    # 8. Huấn luyện và trả về nhãn cụm
    def fit_predict(self, X):

        self.fit(X)

        return self.labels_


# 9. Ham fit_predict cap module de Runner goi truc tiep
def fit_predict(X, n_clusters=3, max_iter=100, random_state=None):

    model = KMedoids(
        n_clusters=n_clusters,
        max_iter=max_iter,
        random_state=random_state
    )

    return model.fit_predict(X)
