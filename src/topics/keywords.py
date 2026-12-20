"""Topic keyword extraction using c-TF-IDF. Owner: TV4 – Ngọc Minh."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


def extract_keywords(
    texts,
    cluster_labels,
    top_n=10,
    ngram_range=(1, 2),
    stop_words=None,
):
    if len(texts) != len(cluster_labels):
        raise ValueError("texts va cluster_labels phai co cung do dai.")
    if len(texts) == 0:
        raise ValueError("Danh sach texts khong duoc rong.")
    if top_n < 1:
        raise ValueError("top_n phai lon hon 0.")
    if any(pd.isna(label) for label in cluster_labels):
        raise ValueError("cluster_labels khong duoc chua gia tri thieu.")

    data = pd.DataFrame({"text": texts, "cluster_id": cluster_labels})
    data["text"] = data["text"].fillna("").astype(str)

    cluster_docs = (
        data.groupby("cluster_id", sort=True)["text"]
        .apply(lambda x: " ".join(x))
        .reset_index()
    )

    vectorizer = CountVectorizer(
        ngram_range=ngram_range,
        stop_words=stop_words,
        token_pattern=r"(?u)\b\w+\b",  # Giữ được từ ghép kiểu tai_nghe
    )
    count_matrix = vectorizer.fit_transform(cluster_docs["text"])
    terms = vectorizer.get_feature_names_out()

    # Chặn lỗi chia cho 0 nếu có cụm toàn chuỗi rỗng
    words_per_cluster = np.asarray(count_matrix.sum(axis=1)).ravel().astype(float)
    inv_words = np.divide(1.0, words_per_cluster, out=np.zeros_like(words_per_cluster), where=words_per_cluster > 0)
    tf = count_matrix.multiply(inv_words[:, np.newaxis])

    average_words = words_per_cluster.mean() if words_per_cluster.size else 1.0
    total_term_frequency = np.asarray(count_matrix.sum(axis=0)).ravel().astype(float)
    idf = np.log(1.0 + average_words / np.maximum(total_term_frequency, 1.0))

    ctfidf = tf.multiply(idf).tocsr()

    results = []
    for i, cluster_id in enumerate(cluster_docs["cluster_id"]):
        scores = np.asarray(ctfidf[i].toarray()).ravel()
        top_indices = np.argsort(scores)[::-1][:top_n]
        rank = 1
        for index in top_indices:
            if scores[index] <= 0:
                continue
            results.append({
                "cluster_id": cluster_id,
                "keyword": terms[index],
                "weight": float(scores[index]),
                "rank": rank,
            })
            rank += 1

    return pd.DataFrame(results, columns=["cluster_id", "keyword", "weight", "rank"])
