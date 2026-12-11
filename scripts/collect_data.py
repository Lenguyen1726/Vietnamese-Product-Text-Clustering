# Gọi quy trình thu thập dữ liệu từ Chợ Tốt, lưu CSV và Excel
# python scripts/collect_data.py --check     (thử kết nối từng danh mục)
# python scripts/collect_data.py             (lần đầu: cào và ĐÓNG BĂNG đúng 3000 bài thô vào data/raw;
#                                             đảm bảo sau lọc còn >= 2500 bài sạch để preprocess bốc đúng 2500;
#                                             các lần sau: dùng lại file đó, không cào lại)
# python scripts/collect_data.py --refresh   (chủ động cào lại tập dữ liệu mới, ghi đè data/raw)
# python scripts/collect_data.py --raw N --target M  (đổi số bài thô / số bài sạch tối thiểu)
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
parser.add_argument("--raw", type=int, default=config.RAW_TARGET, help="số bài thô cố định")
parser.add_argument("--target", type=int, default=config.CLEAN_TARGET, help="số bài sạch tối thiểu phải có sau lọc")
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


def fit_raw(df):
    """Cắt về đúng args.raw dòng đầu. Trả về (df, đủ hay chưa, số bài sạch)"""
    if len(df) < args.raw:
        return df, False, None
    out = df.iloc[:args.raw].reset_index(drop=True)
    n = count_clean(out)
    return out, n >= args.target, n


def save_raw(df):
    save_csv(df, config.RAW_CSV)
    excel = df[["listing_id", "product_name", "description", "product_details", "category", "category_path", "url"]]
    excel.columns = ["Mã bài", "Tên sản phẩm", "Mô tả sản phẩm", "Chi tiết sản phẩm", "Danh mục", "Đường dẫn danh mục", "Link"]
    save_excel({"San pham": excel}, config.RAW_XLSX)


start = time.time()
resume = not args.refresh  # mặc định giữ các bài đã cào trong checkpoint, chỉ cào thêm phần thiếu
if not args.refresh and config.RAW_CSV.exists():
    existing = read_csv(config.RAW_CSV)
    if len(existing) == args.raw and count_clean(existing) >= args.target:
        print(f"Dữ liệu đã đóng băng ({args.raw} dòng thô): dùng lại, không cào, không ghi đè.")
        print("Muốn lấy dữ liệu mới thì chạy thêm --refresh")
        sys.exit(0)
    df, ok, n = fit_raw(existing)
    if ok:
        save_raw(df)
        print(f"Cắt dữ liệu có sẵn về {len(df)} dòng thô ({n} bài sạch)")
        sys.exit(0)

raw_target = int(args.raw * 1.15)
for attempt in range(6):
    full = collect.collect(raw_target, args.workers, resume=resume, seed=args.seed)
    df, ok, n = fit_raw(full)
    print(f"Đã cào {len(full)} | thô sau cắt {len(df)} | sạch {n} | cần {args.raw} thô, >= {args.target} sạch")
    if ok:
        break
    raw_target = int(raw_target * 1.3)
    resume = True
if not ok:
    print(f"CẢNH BÁO: nguồn chưa đủ ({len(df)} thô, {n} sạch). Lưu tạm, chạy lại để cào thêm.")
save_raw(df)
print(f"Đã lưu {len(df)} dòng trong {time.time() - start:.0f} giây: {config.RAW_CSV}")
