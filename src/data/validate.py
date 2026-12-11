# Kiểm tra dữ liệu thiếu, trùng lặp, không hợp lệ
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from src import config

REQUIRED = ["listing_id", "product_name", "description", "category_group"]


def check_missing(df):
    result = []
    for col in df.columns:
        empty = df[col].isna() | (df[col].astype(str).str.strip() == "")
        result.append({"cot": col, "so_dong_thieu": int(empty.sum()), "ti_le_%": round(empty.mean() * 100, 2)})
    return pd.DataFrame(result)


def normalize(series):
    return series.fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def find_near_duplicates(texts):
    """Trả về vị trí các dòng gần giống một dòng đứng trước (ví dụ chỉ khác màu)"""
    if len(texts) < 2:
        return set()
    X = TfidfVectorizer().fit_transform(texts)
    nn = NearestNeighbors(metric="cosine", radius=1 - config.NEAR_DUP).fit(X)
    neighbors = nn.radius_neighbors(X, return_distance=False)
    removed = set()
    for i, near in enumerate(neighbors):
        if i in removed:
            continue
        for j in near:
            if j > i:
                removed.add(int(j))
    return removed


def validate(df):
    """Trả về (dữ liệu hợp lệ, dữ liệu bị loại kèm lý do). Cần có cột clean_text."""
    df = df.reset_index(drop=True).copy()
    df["reason"] = ""

    def mark(mask, reason):
        df.loc[mask & (df["reason"] == ""), "reason"] = reason

    for col in REQUIRED:
        mark(normalize(df[col]) == "", f"thiếu {col}")
    mark(df["clean_text"].fillna("").str.split().str.len() < config.MIN_WORDS, "mô tả quá ngắn")

    # kiểm tra trùng chỉ trên các dòng còn hợp lệ
    ok = df[df["reason"] == ""]
    mark(df.index.isin(ok.index[ok["listing_id"].duplicated()]), "trùng mã sản phẩm")
    ok = df[df["reason"] == ""]
    mark(df.index.isin(ok.index[normalize(ok["clean_text"]).duplicated()]), "trùng nội dung")
    ok = df[df["reason"] == ""]
    near = find_near_duplicates(ok["clean_text"].tolist())
    mark(df.index.isin([ok.index[i] for i in near]), "gần trùng")

    valid = df[df["reason"] == ""].drop(columns="reason").reset_index(drop=True)
    removed = df[df["reason"] != ""].reset_index(drop=True)
    return valid, removed
