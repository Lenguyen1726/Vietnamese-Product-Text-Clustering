# Kiểm tra dữ liệu thiếu, trùng lặp, không hợp lệ
import numpy as np
import pandas as pd
from scipy import sparse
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

CATEGORY_TO_GROUP = {
    "điện thoại": "Điện thoại",
    "máy tính bảng": "Máy tính bảng",
    "laptop": "Laptop",
    "máy tính để bàn": "Máy tính để bàn",
    "máy ảnh, máy quay": "Máy ảnh, máy quay",
    "tivi, âm thanh": "Tivi, Âm thanh",
    "phụ kiện (màn hình, chuột...)": "Phụ kiện (Màn hình, Chuột...)",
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


# ---------------------------------------------------------------------------
# TV1 – Kiểm tra tính nhất quán Dataset và sự thẳng hàng của các ma trận vector
# ---------------------------------------------------------------------------
VALID_SPLITS = {"train", "dev", "test"}
DATASET_COLUMNS = REQUIRED + ["category", "clean_text", "tokens"]


def _row(check, passed, detail=""):
    return {"check": check, "passed": bool(passed), "detail": str(detail)}


def check_dataset_consistency(df, splits):
    """Kiểm tra listings_clean.csv và splits.csv có nhất quán với nhau không.
    Trả về DataFrame (check, passed, detail). Không sửa dữ liệu."""
    rows = []
    missing_cols = [c for c in DATASET_COLUMNS if c not in df.columns]
    rows.append(_row("dataset có đủ cột bắt buộc", not missing_cols, f"thiếu: {missing_cols}" if missing_cols else ""))
    if missing_cols:
        return pd.DataFrame(rows)

    ids = df["listing_id"].astype(str).str.strip()
    rows.append(_row("listing_id không rỗng", not (ids == "").any(), f"{int((ids == '').sum())} dòng rỗng"))
    rows.append(_row("listing_id không trùng", not ids.duplicated().any(), f"{int(ids.duplicated().sum())} dòng trùng"))
    rows.append(_row("tokens không rỗng", not (df["tokens"].fillna("").str.strip() == "").any(),
                     f"{int((df['tokens'].fillna('').str.strip() == '').sum())} dòng rỗng"))
    rows.append(_row("clean_text không rỗng", not (normalize(df["clean_text"]) == "").any(),
                     f"{int((normalize(df['clean_text']) == '').sum())} dòng rỗng"))
    _, n_wrong = fix_category_group(df)
    rows.append(_row("category_group khớp category", n_wrong == 0, f"{n_wrong} dòng lệch"))

    for col in ("listing_id", "split"):
        if col not in splits.columns:
            rows.append(_row(f"splits có cột {col}", False, "thiếu cột"))
            return pd.DataFrame(rows)
    sids = splits["listing_id"].astype(str).str.strip()
    rows.append(_row("số dòng dataset = số dòng splits", len(df) == len(splits), f"{len(df)} vs {len(splits)}"))
    rows.append(_row("listing_id trong splits không trùng", not sids.duplicated().any(), f"{int(sids.duplicated().sum())} dòng trùng"))
    same_set = set(ids) == set(sids)
    rows.append(_row("dataset và splits cùng tập listing_id", same_set,
                     f"chỉ có ở dataset: {len(set(ids) - set(sids))}, chỉ có ở splits: {len(set(sids) - set(ids))}"))
    same_order = len(df) == len(splits) and bool((ids.values == sids.values).all())
    rows.append(_row("dataset và splits cùng thứ tự dòng", same_order, "" if same_order else "thứ tự listing_id khác nhau"))
    bad_split = sorted(set(splits["split"].astype(str)) - VALID_SPLITS)
    rows.append(_row("giá trị split hợp lệ (train/dev/test)", not bad_split, f"không hợp lệ: {bad_split}" if bad_split else ""))
    if same_order and "category_group" in splits.columns:
        same_group = bool((df["category_group"].values == splits["category_group"].values).all())
        rows.append(_row("category_group của dataset và splits trùng nhau", same_group))
    if same_order and not bad_split:
        table = pd.crosstab(df["category_group"].values, splits["split"].values)
        missing_split = [s for s in VALID_SPLITS if s not in table.columns or (table[s] == 0).any()]
        rows.append(_row("mỗi nhóm danh mục có mặt ở cả train/dev/test", not missing_split, f"thiếu ở: {missing_split}" if missing_split else ""))
    return pd.DataFrame(rows)


def check_vector_alignment(name, X, mapping, df):
    """Kiểm tra ma trận X thẳng hàng với dataset: cùng số dòng, cùng listing_id, cùng thứ tự.
    mapping cần có listing_id; cột vị trí dòng là row_index (hoặc row)."""
    rows = []
    n = X.shape[0]
    rows.append(_row(f"[{name}] số dòng ma trận = số dòng mapping", n == len(mapping), f"{n} vs {len(mapping)}"))
    rows.append(_row(f"[{name}] số dòng ma trận = số dòng dataset", n == len(df), f"{n} vs {len(df)}"))
    if "listing_id" not in mapping.columns:
        rows.append(_row(f"[{name}] mapping có listing_id", False, "thiếu cột"))
        return pd.DataFrame(rows)
    mids = mapping["listing_id"].astype(str).str.strip().values
    dids = df["listing_id"].astype(str).str.strip().values
    ok_order = len(mids) == len(dids) and bool((mids == dids).all())
    rows.append(_row(f"[{name}] listing_id và thứ tự dòng khớp dataset", ok_order, "" if ok_order else "listing_id/thứ tự khác dataset"))
    pos_col = next((c for c in ("row_index", "row") if c in mapping.columns), None)
    if pos_col is None:
        rows.append(_row(f"[{name}] mapping có cột row_index", False, "thiếu cột"))
    else:
        ok_pos = bool((mapping[pos_col].to_numpy() == np.arange(len(mapping))).all())
        rows.append(_row(f"[{name}] {pos_col} chạy 0..N-1 đúng thứ tự", ok_pos))
    if "split" in mapping.columns and "split" in df.columns and ok_order:
        rows.append(_row(f"[{name}] split trong mapping khớp dataset", bool((mapping["split"].astype(str).values == df["split"].astype(str).values).all())))
    if sparse.issparse(X):
        finite = bool(np.isfinite(X.data).all())
        n_zero = int((X.getnnz(axis=1) == 0).sum())
    else:
        finite = bool(np.isfinite(X).all())
        n_zero = int((np.abs(X).sum(axis=1) == 0).sum())
    rows.append(_row(f"[{name}] ma trận không có NaN/Inf", finite))
    rows.append(_row(f"[{name}] số vector toàn 0 (thông tin)", True, f"{n_zero} dòng"))
    return pd.DataFrame(rows)


def raise_if_failed(report, title="Kiểm tra"):
    """Ném lỗi nếu có dòng passed == False trong bảng báo cáo."""
    failed = report[~report["passed"]]
    if len(failed):
        lines = "\n".join(f" - {r.check}: {r.detail}" for r in failed.itertuples())
        raise ValueError(f"{title} thất bại ({len(failed)} lỗi):\n{lines}")
