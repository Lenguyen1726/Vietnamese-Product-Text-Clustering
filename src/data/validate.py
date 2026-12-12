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


# Tên nhóm đúng ứng với từng category thật do Chợ Tốt trả về (category lấy từ API nên đáng tin hơn)
CATEGORY_TO_GROUP = {
    "điện thoại": "Điện thoại",
    "máy tính bảng": "Máy tính bảng",
    "laptop": "Laptop",
    "máy tính để bàn": "Máy tính để bàn",
    "máy ảnh, máy quay": "Máy ảnh, máy quay",
    "tivi, âm thanh": "Tivi, âm thanh",
    "phụ kiện (màn hình, chuột...)": "Thiết bị đeo thông minh",
    "linh kiện (ram, card...)": "Linh kiện máy tính",
}


def fix_category_group(df):
    """Chỉ sửa những dòng có category_group không khớp với category; dòng đúng giữ nguyên.
    Trả về (dữ liệu đã sửa, số dòng đã sửa)."""
    df = df.copy()
    expected = normalize(df["category"]).map(CATEGORY_TO_GROUP)
    wrong = expected.notna() & (expected != df["category_group"])
    df.loc[wrong, "category_group"] = expected[wrong]
    if "category_path" in df.columns:  # category_path sao chép từ cùng nguồn nên sai cùng dòng
        df.loc[wrong, "category_path"] = expected[wrong]
    return df, int(wrong.sum())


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
