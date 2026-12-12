"""Starter file. Owner: TV4 – Ngọc Minh."""


import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


def extract_keywords(
    texts,
    cluster_labels,
    top_n=10,
    ngram_range=(1, 2),
    stop_words=None
):
    # 1. Kiem tra du lieu dau vao
    if len(texts) != len(cluster_labels):
        raise ValueError("texts va cluster_labels phai co cung do dai.")

    if len(texts) == 0:
        raise ValueError("Danh sach texts khong duoc rong.")

    if top_n < 1:
        raise ValueError("top_n phai lon hon 0.")

    if any(pd.isna(label) for label in cluster_labels):
        raise ValueError("cluster_labels khong duoc chua gia tri thieu.")

    # 2. Tao DataFrame de ket hop van ban va nhan cum
    data = pd.DataFrame({
        "text": texts,
        "cluster_id": cluster_labels
    })

    data["text"] = data["text"].fillna("").astype(str)

    # 3. Gom van ban theo tung cum
    cluster_docs = data.groupby(
        "cluster_id",
        sort=False
    )["text"].apply(lambda x: " ".join(x)).reset_index()

    # 4. Dem tan suat tu trong tung cum
    vectorizer = CountVectorizer(
        ngram_range=ngram_range,
        stop_words=stop_words
    )

    count_matrix = vectorizer.fit_transform(
        cluster_docs["text"]
    )

    terms = vectorizer.get_feature_names_out()

    # 5. Tinh tong so tu cua tung cum
    words_per_cluster = np.asarray(
        count_matrix.sum(axis=1)
    ).ravel()

    # 6. Tinh TF
    tf = count_matrix.multiply(
        (1 / words_per_cluster)[:, np.newaxis]
    )

    # 7. Tinh IDF
    average_words = words_per_cluster.mean()

    total_term_frequency = np.asarray(
        count_matrix.sum(axis=0)
    ).ravel()

    idf = np.log(
        1 + average_words / total_term_frequency
    )

    # 8. Tinh trong so c-TF-IDF
    ctfidf = tf.multiply(idf)
    # Chuyển COO sang CSR để có thể truy cập từng hàng
    ctfidf = ctfidf.tocsr()

    # 9. Lay top_n tu khoa cua tung cum
    results = []

    for i, cluster_id in enumerate(cluster_docs["cluster_id"]):
        scores = np.asarray(
            ctfidf[i].toarray()
        ).ravel()

        top_indices = np.argsort(scores)[::-1][:top_n]

        rank = 1

        for index in top_indices:
            if scores[index] <= 0:
                continue

            results.append({
                "cluster_id": cluster_id,
                "keyword": terms[index],
                "weight": scores[index],
                "rank": rank
            })

            rank += 1

    # 10. Tra ve DataFrame
    return pd.DataFrame(results)

