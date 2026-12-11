import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.utils.io import read_csv, to_output
from src.vectorization.tfidf import make_tfidf

df = read_csv(config.CLEAN_CSV)
splits = read_csv(config.SPLITS_CSV)
assert list(df["listing_id"]) == list(splits["listing_id"]), "Sai thứ tự listing_id"
df["tokens"] = df["tokens"].fillna("")
make_tfidf(df, splits)

to_output(config.X_TFIDF, config.VECTORIZER, config.VECTOR_INDEX, sub="vectors")
print("Đã lưu kết quả vào", config.OUTPUT_DIR)
