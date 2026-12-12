# EDA: mỗi phần là một hàm riêng
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.data.validate import check_missing, fix_category_group, normalize
from src.utils.io import save_csv

try:
    from nltk import FreqDist
except ImportError:
    FreqDist = Counter


def save_chart(name, title, xlabel="", ylabel=""):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(config.EDA_DIR / name, dpi=150)
    plt.close()


def count_words(series):
    return series.fillna("").astype(str).str.split().str.len()


# ===== PHẦN 1: DỮ LIỆU THIẾU =====
def eda_missing(raw):
    table = check_missing(raw)
    save_csv(table, config.EDA_DIR / "missing_values.csv")
    missing = int((normalize(raw["description"]) == "").sum())
    plt.figure(figsize=(5, 4))
    plt.bar(["Có mô tả", "Thiếu mô tả"], [len(raw) - missing, missing])
    save_chart("missing_description.png", "Tình trạng mô tả", ylabel="Số bài")
    return missing


# ===== PHẦN 2: DỮ LIỆU TRÙNG =====
def eda_duplicates(raw, removed):
    rows = []
    for col in ["listing_id", "product_name", "description"]:
        values = normalize(raw[col])
        values = values[values != ""]
        rows.append({"cot_kiem_tra": col, "so_dong_trung": int(values.duplicated().sum())})
    save_csv(pd.DataFrame(rows), config.EDA_DIR / "duplicates.csv")
    reasons = removed["reason"].value_counts().rename_axis("ly_do").reset_index(name="so_dong")
    save_csv(reasons, config.EDA_DIR / "removed_reasons.csv")


# ===== PHẦN 3: ĐỘ DÀI VÀ DANH MỤC =====
def eda_distribution(raw, clean):
    for col, name in [("product_name", "title"), ("description", "description")]:
        plt.figure(figsize=(8, 4))
        plt.hist(count_words(raw[col]), bins=40, alpha=0.6, label="Trước xử lý")
        plt.hist(count_words(clean[col]), bins=40, alpha=0.6, label="Sau lọc")
        plt.legend()
        save_chart(f"{name}_length_distribution.png", f"Độ dài {col}", "Số từ", "Số bài")
    table = pd.DataFrame({"truoc": raw["category_group"].value_counts(),
                          "sau": clean["category_group"].value_counts()}).fillna(0).astype(int)
    table.plot.barh(figsize=(10, 5))
    save_chart("category_distribution.png", "Số bài theo ngành hàng", "Số bài")
    save_csv(table.rename_axis("nganh_hang").reset_index(), config.EDA_DIR / "category_counts.csv")


# ===== PHẦN 4: TẦN SUẤT TỪ, VIẾT TẮT, ĐƠN VỊ, QUẢNG CÁO =====
def eda_text(raw, clean):
    freq = FreqDist(" ".join(clean["tokens"].fillna("")).split())
    top = pd.DataFrame(freq.most_common(30), columns=["tu", "so_lan"])
    save_csv(top, config.EDA_DIR / "word_frequency.csv")
    top.iloc[::-1].plot.barh(x="tu", y="so_lan", figsize=(8, 8), legend=False)
    save_chart("word_frequency.png", "30 từ xuất hiện nhiều nhất", "Số lần")

    text = raw["description"].fillna("").astype(str)
    abbr = Counter(" ".join(text).split())
    abbr = [(w, c) for w, c in abbr.most_common() if w.isalpha() and w.isupper() and 2 <= len(w) <= 5]
    units = Counter(u.lower() for t in text for u in
                    __import__("re").findall(r"\d\s*(kg|g|ml|l|cm|mm|inch|w|gb|mah)\b", t, flags=2))
    sentences = Counter(s.strip() for t in text for s in set(t.split("\n")) if len(s.split()) >= 8)
    rows = [("viet_tat", w, c) for w, c in abbr[:20]]
    rows += [("don_vi", w, c) for w, c in units.most_common()]
    rows += [("cau_lap_lai", w, c) for w, c in sentences.most_common(10) if c > 1]
    save_csv(pd.DataFrame(rows, columns=["loai", "noi_dung", "so_lan"]), config.EDA_DIR / "observations.csv")
    return top


def run_eda(raw, clean, removed):
    raw, _ = fix_category_group(raw)  # dữ liệu thô còn nhãn nhóm cũ, sửa để cột "trước" khớp với "sau"
    missing = eda_missing(raw)
    eda_duplicates(raw, removed)
    eda_distribution(raw, clean)
    top = eda_text(raw, clean)

    summary = pd.DataFrame([
        ("Số bài thu thập", len(raw)),
        ("Số bài bị loại", len(removed)),
        ("Số bài sạch", len(clean)),
        ("Số bài thiếu mô tả", missing),
        ("Tỷ lệ thiếu mô tả (%)", round(missing / len(raw) * 100, 2)),
        ("Số ngành hàng", clean["category_group"].nunique()),
        ("Số từ trung vị của tiêu đề", count_words(clean["product_name"]).median()),
        ("Số từ trung vị của mô tả", count_words(clean["description"]).median()),
    ], columns=["chi_so", "gia_tri"])
    save_csv(summary, config.EDA_DIR / "eda_summary.csv")

    counts = clean["category_group"].value_counts()
    notes = f"""# Nhận xét EDA (sinh tự động từ số liệu)
- Thu {len(raw)} bài, loại {len(removed)}, còn {len(clean)} bài.
- Thiếu mô tả: {missing} bài ({missing / len(raw):.1%}).
- Ngành nhiều nhất: {counts.index[0]} ({counts.iloc[0]}); ít nhất: {counts.index[-1]} ({counts.iloc[-1]}).
- Các từ phổ biến: {", ".join(top["tu"].head(10))}.
"""
    (config.EDA_DIR / "nhan_xet.md").write_text(notes, encoding="utf-8")
    print(summary.to_string(index=False))
