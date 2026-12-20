"""Select explainable product phrases on Train without replacing the base captions."""

from __future__ import annotations

import pandas as pd

from src.topics.caption import generate_captions, normalize_text
from src.topics.keywords import extract_keywords


def _matches(phrase, documents):
    needle = f" {normalize_text(phrase)} "
    return [key for key, text in documents.items() if needle in text]


def build_title_captions(train: pd.DataFrame) -> pd.DataFrame:
    """Rank 2–5 word phrases by title c-TF-IDF, verifying support per product.

    A joint cluster document can introduce n-grams spanning different products.
    Verify both the title and the cleaned document for each supporting ID.
    """
    if train.empty or not train.split.eq("train").all():
        raise ValueError("Caption chỉ dùng các bài Train.")
    ids = train.listing_id
    if (
        ids.isna().any()
        or ids.astype(str).str.strip().eq("").any()
        or ids.astype(str).duplicated().any()
    ):
        raise ValueError("Cần mã bài không rỗng và duy nhất.")
    titles = train.product_name.fillna("").map(normalize_text)
    labels = train.cluster_id.tolist()
    texts = train.clean_text.fillna("").tolist()
    if titles.str.split().str.len().max() < 2:
        phrases = pd.DataFrame(columns=["cluster_id", "keyword", "weight"])
    else:
        phrases = extract_keywords(titles.tolist(), labels, top_n=100, ngram_range=(2, 5))
    phrases["length"] = phrases.keyword.str.split().str.len()
    phrases = phrases.sort_values(["weight", "length", "keyword"], ascending=[False, False, True])
    chosen, used, counts = [], set(), {}
    for c, group in train.groupby("cluster_id", sort=True):
        by_title = {
            r.listing_id: f" {normalize_text(r.product_name)} "
            for r in group.fillna("").itertuples()
        }
        by_body = {
            r.listing_id: f" {normalize_text(r.clean_text)} " for r in group.fillna("").itertuples()
        }
        for row in phrases[phrases.cluster_id.eq(c)].itertuples():
            phrase = row.keyword
            if phrase in used or not any(ch.isalpha() for ch in phrase):
                continue
            matches = _matches(phrase, by_title)
            joint = set(_matches(phrase, by_body)).intersection(matches)
            if len(joint) < 2:
                continue
            used.add(phrase)
            chosen.append({"cluster_id": c, "keyword": phrase, "weight": row.weight})
            counts[c] = (len(matches), row.weight, "|".join(sorted(joint)[:3]))
            break
    # Retain TV4's support calculation and review flag. The original topic table
    # is the fallback display if no new candidate is supported.
    eligible = pd.DataFrame(chosen, columns=["cluster_id", "keyword", "weight"])
    result = generate_captions(texts, labels, eligible)
    result["example_ids"] = ""
    for i, c in result.cluster_id.items():
        n, weight, examples = counts.get(c, (0, 0.0, ""))
        result.loc[i, "title_count"] = n
        result.loc[i, "title_weight"] = weight
        result.loc[i, "example_ids"] = examples
    result["title_count"] = result.title_count.astype(int)
    return result[
        [
            "cluster_id",
            "caption",
            "support_count",
            "needs_review",
            "title_count",
            "title_weight",
            "example_ids",
        ]
    ]
