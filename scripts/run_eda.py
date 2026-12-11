import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.analysis.eda import run_eda
from src.utils.io import read_csv

raw = read_csv(config.RAW_CSV)
clean = read_csv(config.CLEAN_CSV)
removed = read_csv(config.PROCESSED_DIR / "listings_removed.csv")
run_eda(raw, clean, removed)
print("Đã chạy EDA, kết quả lưu ở:", config.EDA_DIR)

