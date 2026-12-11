# Gọi quy trình thu thập dữ liệu từ Chợ Tốt, lưu CSV và Excel
# python scripts/collect_data.py --check     (thử kết nối từng danh mục)
# python scripts/collect_data.py             (cào tối thiểu 1700 bài thô, lọc để sau)
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.data import collect
from src.utils.io import save_csv, save_excel, to_output

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true", help="chỉ thử kết nối")
parser.add_argument("--target", type=int, default=1700, help="số bài thô tối thiểu cần cào (lọc để sau)")
parser.add_argument("--workers", type=int, default=8)
args = parser.parse_args()

if args.check:
    n = collect.check_source()
    print(f"{n}/{len(config.CATEGORIES)} danh mục hoạt động")
    sys.exit(0 if n == len(config.CATEGORIES) else 1)

start = time.time()
df = collect.collect(args.target, args.workers)
save_csv(df, config.RAW_CSV)
excel = df[["listing_id", "product_name", "description", "product_details", "category", "category_path", "url"]]
excel.columns = ["Mã bài", "Tên sản phẩm", "Mô tả sản phẩm", "Chi tiết sản phẩm", "Danh mục", "Đường dẫn danh mục", "Link"]
save_excel({"San pham": excel}, config.RAW_XLSX)
print(f"Đã lưu {len(df)} dòng trong {time.time() - start:.0f} giây: {config.RAW_CSV}")
to_output(config.RAW_CSV, config.RAW_XLSX, sub="data")
if len(df) <= 1600:
    sys.exit(f"CHƯA ĐỦ trên 1600 bài thô ({len(df)}). Chạy lại (checkpoint chạy tiếp) hoặc thêm --target 2200")
print("Đã lưu kết quả vào", config.OUTPUT_DIR)
