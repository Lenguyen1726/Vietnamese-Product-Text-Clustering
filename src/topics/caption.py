"""Cluster caption generation (c-TF-IDF + optional Gemini LLM). Owner: TV4 – Ngọc Minh."""

import os
import re
import pandas as pd


def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def count_phrase_support(phrase, texts):
    phrase = normalize_text(phrase)
    if phrase == "":
        return 0
    support_count = 0
    for text in texts:
        normalized_text = normalize_text(text)
        if f" {phrase} " in f" {normalized_text} ":
            support_count += 1
    return support_count


def generate_captions(
    texts,
    cluster_labels,
    keywords_df,
    top_candidates=20,
):
    if len(texts) != len(cluster_labels):
        raise ValueError("texts va cluster_labels phai co cung do dai.")
    if len(texts) == 0:
        raise ValueError("Danh sach texts khong duoc rong.")
    if top_candidates < 1:
        raise ValueError("top_candidates phai lon hon 0.")
    if any(pd.isna(label) for label in cluster_labels):
        raise ValueError("cluster_labels khong duoc chua gia tri thieu.")

    required_columns = {"cluster_id", "keyword", "weight"}
    if not required_columns.issubset(keywords_df.columns):
        raise ValueError("keywords_df phai co cac cot: cluster_id, keyword, weight.")

    data = pd.DataFrame({"text": texts, "cluster_id": cluster_labels})
    data["text"] = data["text"].fillna("").astype(str)

    cluster_ids = sorted(data["cluster_id"].drop_duplicates().tolist())
    results = []
    used_captions = set()

    for cluster_id in cluster_ids:
        cluster_texts = data[data["cluster_id"] == cluster_id]["text"].tolist()
        cluster_keywords = (
            keywords_df[keywords_df["cluster_id"] == cluster_id]
            .copy()
            .sort_values(by="weight", ascending=False)
        )
        candidates = cluster_keywords.head(top_candidates)

        selected_caption = None
        selected_support = 0

        for keyword in candidates["keyword"]:
            keyword = str(keyword).strip()
            word_count = len(keyword.split())
            if word_count < 2 or word_count > 5:
                continue

            support = count_phrase_support(keyword, cluster_texts)
            if support < 2:
                continue

            normalized_caption = normalize_text(keyword)
            if normalized_caption in used_captions:
                continue

            selected_caption = keyword
            selected_support = support
            break

        needs_review = False
        if selected_caption is None:
            if len(cluster_keywords) > 0:
                fallback_keyword = str(cluster_keywords.iloc[0]["keyword"]).strip()
                selected_caption = f"Cụm {cluster_id} - {fallback_keyword}"
                selected_support = count_phrase_support(fallback_keyword, cluster_texts)
            else:
                selected_caption = f"Cụm {cluster_id}"
                selected_support = 0
            needs_review = True

        used_captions.add(normalize_text(selected_caption))
        results.append({
            "cluster_id": cluster_id,
            "caption": selected_caption,
            "support_count": selected_support,
            "needs_review": needs_review,
        })

    return pd.DataFrame(results)


def add_llm_captions(
    captions_df,
    keywords_df,
    representatives_df,
    model_name="gemini-2.5-flash",
    api_key=None,
):
    """Sinh thêm cột caption_llm bằng Google Gemini API (tùy chọn hybrid)."""
    out = captions_df.copy()
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        print("[LLM] Không tìm thấy GEMINI_API_KEY -> bỏ qua bước sinh caption_llm.")
        out["caption_llm"] = ""
        return out

    try:
        from google import genai
    except ImportError:
        print("[LLM] Chưa cài google-genai. Chạy: pip install google-genai")
        out["caption_llm"] = ""
        return out

    client = genai.Client(api_key=key)
    llm_names = []

    for _, row in out.iterrows():
        cid = row["cluster_id"]
        kws = (
            keywords_df[keywords_df["cluster_id"] == cid]
            .sort_values("weight", ascending=False)["keyword"]
            .head(12)
            .tolist()
        )
        reps = (
            representatives_df[representatives_df["cluster_id"] == cid]["text"]
            .head(4)
            .tolist()
        )
        reps_short = [str(t)[:180] for t in reps]

        prompt = (
            "Bạn là chuyên gia tổ chức danh mục sản phẩm thương mại điện tử Việt Nam.\n"
            "Dựa vào từ khóa c-TF-IDF và một vài bài đăng đại diện dưới đây, hãy đặt "
            "DUY NHẤT 1 tên danh mục tiếng Việt ngắn gọn (2 đến 5 từ), có dấu, "
            "không giải thích, không dấu ngoặc kép, không dấu chấm cuối câu.\n\n"
            f"Từ khóa nổi bật: {', '.join(kws)}\n"
            f"Sản phẩm đại diện:\n- " + "\n- ".join(reps_short)
        )

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            name = str(response.text).strip().replace('"', "").replace("'", "")
            name = name.splitlines()[0].strip(" .:-")
        except Exception as exc:
            print(f"[LLM] Lỗi ở cụm {cid}: {exc}")
            name = ""

        llm_names.append(name)

    out["caption_llm"] = llm_names
    return out
