"""Starter file. Owner: TV4 – Ngọc Minh."""


import re
import pandas as pd


def normalize_text(text):
    # Chuyen ve chu thuong
    text = str(text).lower()

    # Thay dau cau bang khoang trang
    text = re.sub(r"[^\w\s]", " ", text)

    # Xoa khoang trang thua
    text = " ".join(text.split())

    return text


def count_phrase_support(phrase, texts):
    # Chuan hoa cum tu can kiem tra
    phrase = normalize_text(phrase)

    if phrase == "":
        return 0

    support_count = 0

    # Kiem tra tung san pham
    for text in texts:
        normalized_text = normalize_text(text)

        # Them khoang trang de tranh khop mot phan tu
        if f" {phrase} " in f" {normalized_text} ":
            support_count += 1

    return support_count


def generate_captions(
    texts,
    cluster_labels,
    keywords_df,
    top_candidates=20
):
    # 1. Kiem tra du lieu dau vao
    if len(texts) != len(cluster_labels):
        raise ValueError(
            "texts va cluster_labels phai co cung do dai."
        )

    if len(texts) == 0:
        raise ValueError("Danh sach texts khong duoc rong.")

    if top_candidates < 1:
        raise ValueError("top_candidates phai lon hon 0.")

    if any(pd.isna(label) for label in cluster_labels):
        raise ValueError("cluster_labels khong duoc chua gia tri thieu.")

    required_columns = {"cluster_id", "keyword", "weight"}

    if not required_columns.issubset(keywords_df.columns):
        raise ValueError(
            "keywords_df phai co cac cot: cluster_id, keyword, weight."
        )

    # 2. Ket hop van ban va nhan cum
    data = pd.DataFrame({
        "text": texts,
        "cluster_id": cluster_labels
    })

    data["text"] = data["text"].fillna("").astype(str)

    # 3. Lay danh sach cac cum
    cluster_ids = data["cluster_id"].drop_duplicates().tolist()

    results = []
    used_captions = set()

    # 4. Tao Caption cho tung cum
    for cluster_id in cluster_ids:

        # Lay cac san pham thuoc cum hien tai
        cluster_texts = data[
            data["cluster_id"] == cluster_id
        ]["text"].tolist()

        # Lay tu khoa cua cum hien tai
        cluster_keywords = keywords_df[
            keywords_df["cluster_id"] == cluster_id
        ].copy()

        # Sap xep theo trong so giam dan
        cluster_keywords = cluster_keywords.sort_values(
            by="weight",
            ascending=False
        )

        candidates = cluster_keywords.head(
            top_candidates
        )

        selected_caption = None
        selected_support = 0

        # 5. Tim cum tu dai dien
        for keyword in candidates["keyword"]:

            keyword = str(keyword).strip()

            # Chi uu tien cum tu tu 2 den 5 tu
            word_count = len(keyword.split())

            if word_count < 2 or word_count > 5:
                continue

            # Dem so san pham chua cum tu
            support = count_phrase_support(
                keyword,
                cluster_texts
            )

            # Can it nhat 2 san pham khac nhau
            if support < 2:
                continue

            # Khong chap nhan Caption bi trung
            normalized_caption = normalize_text(keyword)

            if normalized_caption in used_captions:
                continue

            selected_caption = keyword
            selected_support = support

            break

        # 6. Neu khong tim duoc Caption phu hop
        needs_review = False

        if selected_caption is None:

            if len(cluster_keywords) > 0:
                fallback_keyword = str(
                    cluster_keywords.iloc[0]["keyword"]
                ).strip()

                selected_caption = (
                    f"Cum {cluster_id} - {fallback_keyword}"
                )

                selected_support = count_phrase_support(
                    fallback_keyword,
                    cluster_texts
                )

            else:
                selected_caption = f"Cum {cluster_id}"
                selected_support = 0

            needs_review = True

        # 7. Luu Caption da su dung
        used_captions.add(
            normalize_text(selected_caption)
        )

        results.append({
            "cluster_id": cluster_id,
            "caption": selected_caption,
            "support_count": selected_support,
            "needs_review": needs_review
        })

    return pd.DataFrame(results)

