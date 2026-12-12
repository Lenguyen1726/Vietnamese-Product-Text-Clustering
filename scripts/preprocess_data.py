# Làm sạch -> kiểm tra -> tách từ -> chia tập
import sys

import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.data.split import split_data
from src.data.validate import fix_category_group, validate
from src.text.cleaning import build_text
from src.text.tokenization import tokenize
from src.utils.io import read_csv, save_csv, save_excel, to_output

df = read_csv(config.RAW_CSV)
df["group_cu"] = df["category_group"]  # giữ nhãn cũ chỉ để chia tập y như trước khi sửa
df, n_fixed = fix_category_group(df)  # sửa category_group không khớp category
print(f"Đã sửa category_group cho {n_fixed} dòng không khớp category")
df["clean_text"] = [build_text(n, d) for n, d in zip(df["product_name"], df["description"])]
clean, removed = validate(df)
if len(clean) > config.CLEAN_TARGET:  # dư bài sạch: giữ CLEAN_TARGET dòng đầu
    extra = clean.iloc[config.CLEAN_TARGET:].copy()
    clean = clean.iloc[:config.CLEAN_TARGET].reset_index(drop=True)
    extra["reason"] = "dư so với chỉ tiêu"
    removed = pd.concat([removed, extra], ignore_index=True)
elif len(clean) < config.CLEAN_TARGET:
    print(f"CẢNH BÁO: chỉ có {len(clean)}/{config.CLEAN_TARGET} bài sạch, chạy lại collect_data.py để cào thêm.")
clean["tokens"] = [" ".join(tokenize(t)) for t in clean["clean_text"]]
splits = split_data(clean.assign(category_group=clean["group_cu"]))  # chia theo nhãn cũ để không đổi train/dev/test
splits["category_group"] = clean["category_group"]  # nhưng ghi nhãn đã sửa
clean = clean.drop(columns="group_cu")
removed = removed.drop(columns="group_cu")

save_csv(clean, config.CLEAN_CSV)
save_excel({"Du lieu sach": clean}, config.CLEAN_XLSX)
save_csv(removed, config.PROCESSED_DIR / "listings_removed.csv")
save_csv(splits, config.SPLITS_CSV)
print(f"Thô {len(df)} | loại {len(removed)} | sạch {len(clean)}")
print(splits["split"].value_counts())
if len(clean) <= 1000:
    print("CẢNH BÁO: dữ liệu sạch chưa trên 1000 dòng, hãy cào thêm.")
