"""Starter file. Owner: TV4 – Ngọc Minh."""


import numpy as np
import pandas as pd

from scipy.sparse import issparse
from sklearn.metrics.pairwise import cosine_similarity


def select_representatives(
    X,
    texts,
    cluster_labels,
    listing_ids,
    top_n=3
):
    # Kiểm tra số lượng dữ liệu
    if X.shape[0] != len(texts):
        raise ValueError("Số dòng X không khớp với texts.")

    if X.shape[0] != len(cluster_labels):
        raise ValueError("Số dòng X không khớp với cluster_labels.")

    if X.shape[0] != len(listing_ids):
        raise ValueError("Số dòng X không khớp với listing_ids.")

    if top_n < 1:
        raise ValueError("top_n phải lớn hơn hoặc bằng 1.")

    results = []

    # Chuyển labels thành mảng NumPy
    cluster_labels = np.asarray(cluster_labels)

    # Lấy danh sách cụm
    cluster_ids = sorted(
        pd.Series(cluster_labels).dropna().unique()
    )

    for cluster_id in cluster_ids:

        # Lấy vị trí các sản phẩm thuộc cụm
        indices = np.where(cluster_labels == cluster_id)[0]

        # Lấy vector của cụm
        X_cluster = X[indices]

        # Tính vector trung tâm
        centroid = X_cluster.mean(axis=0)

        # Chuyển centroid thành ma trận 2 chiều
        centroid = np.asarray(centroid).reshape(1, -1)

        # Tính độ tương đồng cosine
        similarities = cosine_similarity(
            X_cluster,
            centroid
        ).ravel()

        # Loại các vector bằng 0
        if issparse(X_cluster):
            valid_mask = np.asarray(
                X_cluster.multiply(X_cluster).sum(axis=1)
            ).ravel() > 0
        else:
            valid_mask = np.linalg.norm(
                np.asarray(X_cluster),
                axis=1
            ) > 0

        # Chỉ giữ sản phẩm có vector hợp lệ
        valid_indices = np.where(valid_mask)[0]

        if len(valid_indices) == 0:
            print(f"Cluster {cluster_id}: Không có vector hợp lệ.")
            continue

        # Sắp xếp theo Cosine Similarity giảm dần
        sorted_indices = valid_indices[
            np.argsort(similarities[valid_indices])[::-1]
        ]

        # Chọn Top N
        selected_indices = sorted_indices[:top_n]

        # Lưu thông tin sản phẩm đại diện
        for rank, local_index in enumerate(selected_indices, start=1):

            original_index = indices[local_index]

            results.append({
                "cluster_id": cluster_id,
                "listing_id": listing_ids[original_index],
                "text": texts[original_index],
                "similarity": similarities[local_index],
                "rank": rank
            })

    # Chuyển kết quả thành DataFrame
    representatives_df = pd.DataFrame(
        results,
        columns=[
            "cluster_id",
            "listing_id",
            "text",
            "similarity",
            "rank"
        ]
    )

    return representatives_df

