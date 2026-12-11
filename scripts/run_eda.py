import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from scipy import sparse

from src import config
from src.analysis.eda import run_eda
from src.utils.io import read_csv, table_md

raw = read_csv(config.RAW_CSV)
clean = read_csv(config.CLEAN_CSV)
removed = read_csv(config.PROCESSED_DIR / "listings_removed.csv")
run_eda(raw, clean, removed)


# Báo cáo TV1 (mục 2.2, tiền xử lý, 3.3) điền số liệu thật -> reports/BAO_CAO_TV1.md
table = read_csv(config.EDA_DIR / "eda_summary.csv")
summary = {k: int(v) if float(v).is_integer() else v for k, v in zip(table["chi_so"], table["gia_tri"])}
reasons_file = config.EDA_DIR / "removed_reasons.csv"
reasons = read_csv(reasons_file) if reasons_file.exists() else pd.DataFrame({"ly_do": ["không có"], "so_bai": [0]})
splits = read_csv(config.SPLITS_CSV)["split"].value_counts()
shape = sparse.load_npz(config.X_TFIDF).shape if config.X_TFIDF.exists() else ("chưa chạy", "")
HEADER = """# Phần báo cáo của TV1

## 2.2 Dữ liệu
Dữ liệu là bài đăng sản phẩm tiếng Việt thu từ Chợ Tốt (chotot.com), thuộc 8 nhóm danh mục đồ điện tử.
Mỗi bài gồm mã bài (listing_id, dạng "ct" + mã tin), tiêu đề, mô tả, thông số, danh mục và đường dẫn.
Chương trình lấy danh sách tin theo danh mục (song song), bài nào thiếu mô tả thì gọi thêm trang chi tiết;
chạy đa luồng, có thử lại khi lỗi và lưu checkpoint. Cào tối thiểu 1700 bài thô rồi mới lọc ở bước tiền xử lý.

## Tiền xử lý
Chuẩn hóa Unicode NFC, bỏ HTML, liên kết, email, số điện thoại, câu mẫu của sàn; chuẩn hóa khoảng trắng
và đơn vị đo (ví dụ "1,5 Lít" thành "1.5l"). Loại bài thiếu trường bắt buộc, mô tả dưới 20 từ, trùng mã,
trùng nội dung, gần trùng (cosine từ 0.95). Tách từ bằng pyvi, tách token bằng NLTK, bỏ stopword.
Đầu vào mô hình gồm tên và mô tả, không ghép danh mục để tránh lộ nhãn.

## 3.3
(Giả định đây là mục kết quả dữ liệu, EDA và TF-IDF; nhóm đối chiếu lại đề cương.)
Số liệu điền sau khi chạy trên dữ liệu thật, lấy từ artifacts/eda/:

"""

report = HEADER + f"""| Chỉ số | Giá trị | Nguồn |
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
Biểu đồ: xem thư mục artifacts/eda/.
"""
(config.REPORT_DIR / "BAO_CAO_TV1.md").write_text(report, encoding="utf-8")
print("Đã lưu báo cáo:", config.REPORT_DIR / "BAO_CAO_TV1.md")
