# Làm sạch -> kiểm tra -> tách từ -> chia tập
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.data.split import split_data
from src.data.validate import validate
from src.text.cleaning import build_text
from src.text.tokenization import tokenize
from src.utils.io import read_csv, save_csv, save_excel, to_output

df = read_csv(config.RAW_CSV)
df["clean_text"] = [build_text(n, d) for n, d in zip(df["product_name"], df["description"])]
clean, removed = validate(df)
clean["tokens"] = [" ".join(tokenize(t)) for t in clean["clean_text"]]
splits = split_data(clean)

save_csv(clean, config.CLEAN_CSV)
save_excel({"Du lieu sach": clean}, config.CLEAN_XLSX)
save_csv(removed, config.PROCESSED_DIR / "listings_removed.csv")
save_csv(splits, config.SPLITS_CSV)
print(f"Thô {len(df)} | loại {len(removed)} | sạch {len(clean)}")
print(splits["split"].value_counts())
if len(clean) <= 1000:
    print("CẢNH BÁO: dữ liệu sạch chưa trên 1000 dòng, hãy cào thêm.")

to_output(config.CLEAN_CSV, config.CLEAN_XLSX, config.SPLITS_CSV,
          config.PROCESSED_DIR / "listings_removed.csv", sub="data")
print("Đã lưu kết quả vào", config.OUTPUT_DIR)
