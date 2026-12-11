import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from scipy import sparse

from src import config
from src.analysis.eda import run_eda
from src.utils.io import read_csv, table_md, to_output

raw = read_csv(config.RAW_CSV)
clean = read_csv(config.CLEAN_CSV)
removed = read_csv(config.PROCESSED_DIR / "listings_removed.csv")
run_eda(raw, clean, removed)

# Bảng tổng quan + thiếu dữ liệu ra thẳng output/, biểu đồ vào output/eda/
to_output(config.EDA_DIR / "eda_summary.csv", config.EDA_DIR / "missing_values.csv")
to_output(config.EDA_DIR)

# Báo cáo TV1 (mục 2.2, tiền xử lý, 3.3) điền số liệu thật -> output/BAO_CAO_TV1.md
table = read_csv(config.EDA_DIR / "eda_summary.csv")
summary = {k: int(v) if float(v).is_integer() else v for k, v in zip(table["chi_so"], table["gia_tri"])}
reasons_file = config.EDA_DIR / "removed_reasons.csv"
reasons = read_csv(reasons_file) if reasons_file.exists() else pd.DataFrame({"ly_do": ["không có"], "so_bai": [0]})
splits = read_csv(config.SPLITS_CSV)["split"].value_counts()
shape = sparse.load_npz(config.X_TFIDF).shape if config.X_TFIDF.exists() else ("chưa chạy", "")
report = (config.ROOT / "docs" / "BAO_CAO_TV1.md").read_text(encoding="utf-8")
report = report.split("| Chỉ số |")[0] + f"""| Chỉ số | Giá trị | Nguồn |
|---|---|---|
| Số bài thu / loại / sạch | {summary.get("Số bài thu thập")} / {summary.get("Số bài bị loại")} / {summary.get("Số bài sạch")} | eda_summary.csv |
| Tỷ lệ thiếu mô tả | {summary.get("Tỷ lệ thiếu mô tả (%)")}% | eda_summary.csv, missing_values.csv |
| Số ngành hàng | {summary.get("Số ngành hàng")} | eda_summary.csv |
| Số từ trung vị tiêu đề / mô tả | {summary.get("Số từ trung vị của tiêu đề")} / {summary.get("Số từ trung vị của mô tả")} | eda_summary.csv |
| Train / Dev / Test | {splits.get("train", 0)} / {splits.get("dev", 0)} / {splits.get("test", 0)} | splits.csv |
| Kích thước ma trận TF-IDF | {shape[0]} x {shape[1]} | X_tfidf.npz |

Lý do loại bài:

{table_md(reasons)}

TF-IDF dùng unigram và bigram, min_df=2, max_df=0.8, tối đa 20000 đặc trưng, sublinear_tf;
vocabulary và IDF chỉ fit trên Train rồi transform toàn bộ theo thứ tự trong vector_index.csv.

{(config.EDA_DIR / "nhan_xet.md").read_text(encoding="utf-8")}
Biểu đồ: xem thư mục output/eda/.
"""
(config.OUTPUT_DIR / "BAO_CAO_TV1.md").write_text(report, encoding="utf-8")
to_output(config.ROOT / "app" / "app.py", sub="app")
print("Đã lưu kết quả vào", config.OUTPUT_DIR)
