# Gọi quy trình thu thập dữ liệu từ Chợ Tốt, lưu CSV và Excel
# python scripts/collect_data.py --check     (thử kết nối từng danh mục)
# python scripts/collect_data.py             (lần đầu: cào và ĐÓNG BĂNG đúng 1700 bài sạch vào data/raw;
#                                             các lần sau: dùng lại file đó, từng dòng từng cột y hệt, không cào lại)
# python scripts/collect_data.py --refresh   (chủ động cào lại tập dữ liệu mới, ghi đè data/raw)
# python scripts/collect_data.py --target N  (đổi số bài sạch)
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.data import collect
from src.data.validate import validate
from src.text.cleaning import build_text
from src.utils.io import read_csv, save_csv, save_excel, to_output

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true", help="chỉ thử kết nối")
parser.add_argument("--target", type=int, default=1700, help="SỐ BÀI SẠCH cố định cần có sau bước làm sạch (raw sẽ được cắt cho khớp)")
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--refresh", action="store_true", help="cào lại từ đầu, ghi đè dữ liệu đã đóng băng")
parser.add_argument("--seed", type=int, default=config.SEED, help="seed ngẫu nhiên (mặc định: seed chung của nhóm)")
args = parser.parse_args()

if args.check:
    n = collect.check_source()
    print(f"{n}/{len(config.CATEGORIES)} danh mục hoạt động")
    sys.exit(0 if n == len(config.CATEGORIES) else 1)



def count_clean(frame):
    tmp = frame.copy()
    tmp["clean_text"] = [build_text(n, d) for n, d in zip(tmp["product_name"], tmp["description"])]
    return len(validate(tmp)[0])


def fit_to_target(df, target):
    """Cắt (hoặc báo thiếu) để sau preprocess_data số bài sạch đúng bằng target"""
    if count_clean(df) < target:
        return df, count_clean(df)
    lo, hi = target, len(df)  # tìm số dòng đầu nhỏ nhất cho ra >= target bài sạch
    while lo < hi:
        mid = (lo + hi) // 2
        if count_clean(df.iloc[:mid]) >= target:
            hi = mid
        else:
            lo = mid + 1
    out = df.iloc[:lo].reset_index(drop=True)
    return out, count_clean(out)


start = time.time()
resume = True  # luôn giữ các bài đã cào, chỉ cào thêm khi thiếu
if args.refresh:
    resume = False
elif config.RAW_CSV.exists():
    existing = read_csv(config.RAW_CSV)
    if count_clean(existing) == args.target:
        print(f"Dữ liệu đã đóng băng ({len(existing)} dòng thô, {args.target} sạch): dùng lại, không cào, không ghi đè.")
        print("Muốn lấy dữ liệu mới thì chạy thêm --refresh")
        sys.exit(0)
    fitted, n = fit_to_target(existing, args.target)
    if n == args.target:  # file cũ thừa bài sạch: cắt theo thứ tự có sẵn, không cào lại
        df = fitted
        print(f"Cắt dữ liệu có sẵn về đúng {args.target} bài sạch (thô {len(df)} dòng)")
        save_csv(df, config.RAW_CSV)
        excel = df[["listing_id", "product_name", "description", "product_details", "category", "category_path", "url"]]
        excel.columns = ["Mã bài", "Tên sản phẩm", "Mô tả sản phẩm", "Chi tiết sản phẩm", "Danh mục", "Đường dẫn danh mục", "Link"]
        save_excel({"San pham": excel}, config.RAW_XLSX)
        sys.exit(0)
raw_target = int(args.target * 1.15)  # ước lượng ban đầu, thiếu thì cào thêm
for attempt in range(5):
    df = collect.collect(raw_target, args.workers, resume=resume, seed=args.seed)
    n_clean = count_clean(df)
    print(f"Thô {len(df)} | sạch {n_clean} | mục tiêu sạch {args.target}")
    if n_clean >= args.target:
        break
    raw_target = int(raw_target * args.target / max(n_clean, 1) * 1.1)
    resume = True  # cào thêm, giữ lại phần đã có
df, n_clean = fit_to_target(df, args.target)
if n_clean != args.target:
    print(f"CẢNH BÁO: chỉ có {n_clean}/{args.target} bài sạch, nguồn không đủ bài hợp lệ.")
else:
    print(f"Cố định {n_clean} bài sạch (thô {len(df)} dòng)")
save_csv(df, config.RAW_CSV)
excel = df[["listing_id", "product_name", "description", "product_details", "category", "category_path", "url"]]
excel.columns = ["Mã bài", "Tên sản phẩm", "Mô tả sản phẩm", "Chi tiết sản phẩm", "Danh mục", "Đường dẫn danh mục", "Link"]
save_excel({"San pham": excel}, config.RAW_XLSX)
print(f"Đã lưu {len(df)} dòng trong {time.time() - start:.0f} giây: {config.RAW_CSV}")
