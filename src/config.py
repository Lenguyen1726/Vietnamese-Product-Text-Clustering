# Cấu hình chung: đường dẫn và random seed (cả nhóm import từ file này)
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

EDA_DIR = ARTIFACT_DIR / "eda"
VECTOR_DIR = ARTIFACT_DIR / "vectors"
VECTORIZER_DIR = ARTIFACT_DIR / "vectorizers"
for folder in [RAW_DIR, PROCESSED_DIR, EDA_DIR, VECTOR_DIR, VECTORIZER_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RAW_CSV = RAW_DIR / "listings_raw.csv"
RAW_XLSX = RAW_DIR / "listings_raw.xlsx"
CHECKPOINT = RAW_DIR / "checkpoint.jsonl"
CLEAN_CSV = PROCESSED_DIR / "listings_clean.csv"
CLEAN_XLSX = PROCESSED_DIR / "listings_clean.xlsx"
SPLITS_CSV = PROCESSED_DIR / "splits.csv"
X_TFIDF = VECTOR_DIR / "X_tfidf.npz"
VECTORIZER = VECTORIZER_DIR / "tfidf_vectorizer.joblib"
VECTOR_INDEX = VECTOR_DIR / "vector_index.csv"

SEED = 42            # do nhóm đề xuất
TRAIN_SIZE = 0.70
DEV_SIZE = 0.15
TEST_SIZE = 0.15
RAW_TARGET = 3000    # số bài thô cố định
CLEAN_TARGET = 2500  # số bài sạch cố định sau lọc
MIN_WORDS = 20       # mô tả ngắn hơn thì loại
NEAR_DUP = 0.95      # cosine >= ngưỡng này coi là gần trùng

# Danh mục Chợ Tốt: (mã cg, tên nhóm). Mã lấy từ tham số cg trên URL chotot.com, kiểm tra bằng --check
CATEGORIES = [
    (5010, "Điện thoại"),
    (5020, "Tivi, Âm thanh"),
    (5030, "Laptop"),
    (5040, "Máy tính bảng"),
    (5050, "Máy ảnh, máy quay"),
    (5060, "Phụ kiện (Màn hình, Chuột...)"),
    (5070, "Máy tính để bàn"),
    (5080, "Linh kiện máy tính"),
]
