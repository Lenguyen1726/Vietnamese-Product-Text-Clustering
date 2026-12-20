"""Word2Vec Skip-gram (Gensim) cho văn bản tiếng Việt đã tokenize.

Quy trình:
    1. Đọc listings_clean.csv + splits.csv, ghép theo listing_id.
    2. Huấn luyện Word2Vec Skip-gram CHỈ trên tập train (tránh rò rỉ dữ liệu).
    3. Vector hóa mỗi bài đăng bằng trung bình các word embedding (mean pooling).
    4. Thống kê OOV theo từng split.
    5. Lưu model (joblib), ma trận vector, mapping và bảng OOV.
    6. Kiểm tra khả năng xử lý tiếng Việt sau tokenization.

Chạy từ thư mục gốc dự án:
    python -m src.vectorization.word2vec
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec

# ---------------------------------------------------------------------------
# Đường dẫn
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
LISTINGS_PATH = DATA_DIR / "listings_clean.csv"
SPLITS_PATH = DATA_DIR / "splits.csv"

VECTORIZER_DIR = ROOT / "artifacts" / "vectorizers"
VECTOR_DIR = ROOT / "artifacts" / "vectors"

MODEL_PATH = VECTORIZER_DIR / "word2vec_skipgram.joblib"
MATRIX_PATH = VECTOR_DIR / "X_word2vec.npy"
MAPPING_PATH = VECTOR_DIR / "word2vec_mapping.csv"
OOV_STATS_PATH = VECTOR_DIR / "word2vec_oov_stats.csv"

# ---------------------------------------------------------------------------
# Siêu tham số
# ---------------------------------------------------------------------------
W2V_PARAMS = dict(
    vector_size=100,   # số chiều embedding
    window=5,          # kích thước cửa sổ ngữ cảnh
    min_count=2,       # bỏ từ xuất hiện < 2 lần trong train
    sg=1,              # 1 = Skip-gram (0 = CBOW)
    negative=5,        # negative sampling
    hs=0,
    sample=1e-3,       # subsampling từ tần suất cao
    epochs=30,         # corpus nhỏ nên train nhiều epoch
    workers=1,         # workers=1 + seed để kết quả tái lập được
    seed=42,
)

SANITY_WORDS = ["laptop", "máy_ảnh", "màn_hình", "chuột", "ram", "ssd", "bán"]


# ---------------------------------------------------------------------------
# Đọc dữ liệu
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    """Đọc listings_clean.csv và splits.csv, ghép theo listing_id."""
    listings = pd.read_csv(LISTINGS_PATH, encoding="utf-8-sig", dtype={"listing_id": str})
    splits = pd.read_csv(SPLITS_PATH, encoding="utf-8-sig", dtype={"listing_id": str})

    df = listings.merge(
        splits[["listing_id", "split"]], on="listing_id", how="left", validate="1:1"
    )
    if df["split"].isna().any():
        raise ValueError(
            f"{df['split'].isna().sum()} bài đăng không có split trong splits.csv"
        )

    df["tokens"] = df["tokens"].fillna("").astype(str)
    df["token_list"] = df["tokens"].str.split()
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Huấn luyện
# ---------------------------------------------------------------------------
def train_word2vec(train_sentences: list[list[str]]) -> Word2Vec:
    """Huấn luyện Word2Vec Skip-gram trên tập train."""
    sentences = [s for s in train_sentences if s]  # bỏ câu rỗng
    model = Word2Vec(sentences=sentences, **W2V_PARAMS)
    print(
        f"[train] Vocab size: {len(model.wv):,} | "
        f"vector_size: {model.vector_size} | docs: {len(sentences):,}"
    )
    return model


# ---------------------------------------------------------------------------
# Vector hóa bài đăng (mean pooling)
# ---------------------------------------------------------------------------
def document_vector(tokens: list[str], model: Word2Vec) -> tuple[np.ndarray, int, int]:
    """Trả về (vector trung bình, số token tổng, số token có trong vocab).

    Nếu không có token nào trong vocab -> vector toàn số 0.
    """
    in_vocab = [t for t in tokens if t in model.wv.key_to_index]
    if in_vocab:
        vec = np.mean([model.wv[t] for t in in_vocab], axis=0)
    else:
        vec = np.zeros(model.vector_size, dtype=np.float32)
    return vec.astype(np.float32), len(tokens), len(in_vocab)


def vectorize_documents(df: pd.DataFrame, model: Word2Vec) -> tuple[np.ndarray, pd.DataFrame]:
    """Tạo ma trận vector (n_docs, vector_size) và bảng mapping."""
    vectors, rows = [], []
    for row_idx, row in df.iterrows():
        vec, n_tokens, n_in_vocab = document_vector(row["token_list"], model)
        vectors.append(vec)
        rows.append(
            {
                "row_index": row_idx,
                "listing_id": row["listing_id"],
                "split": row["split"],
                "category_group": row.get("category_group"),
                "n_tokens": n_tokens,
                "n_in_vocab": n_in_vocab,
                "n_oov": n_tokens - n_in_vocab,
                "oov_rate": (n_tokens - n_in_vocab) / n_tokens if n_tokens else 1.0,
                "has_vector": n_in_vocab > 0,
            }
        )
    X = np.vstack(vectors).astype(np.float32)
    mapping = pd.DataFrame(rows)
    return X, mapping


# ---------------------------------------------------------------------------
# Thống kê OOV
# ---------------------------------------------------------------------------
def compute_oov_stats(mapping: pd.DataFrame) -> pd.DataFrame:
    """Thống kê OOV ở mức token và mức bài đăng theo từng split + tổng."""

    def _stats(g: pd.DataFrame) -> pd.Series:
        n_tokens = g["n_tokens"].sum()
        n_oov = g["n_oov"].sum()
        n_docs = len(g)
        n_no_vec = int((~g["has_vector"]).sum())
        return pd.Series(
            {
                "n_docs": n_docs,
                "n_tokens": int(n_tokens),
                "n_oov_tokens": int(n_oov),
                "token_oov_rate": round(n_oov / n_tokens, 4) if n_tokens else 0.0,
                "n_docs_with_oov": int((g["n_oov"] > 0).sum()),
                "n_docs_no_vector": n_no_vec,
                "doc_no_vector_rate": round(n_no_vec / n_docs, 4) if n_docs else 0.0,
                "mean_doc_oov_rate": round(g["oov_rate"].mean(), 4),
            }
        )

    by_split = mapping.groupby("split")[["n_tokens", "n_oov", "has_vector", "oov_rate"]].apply(_stats)
    order = [s for s in ["train", "dev", "test"] if s in by_split.index]
    by_split = by_split.loc[order]
    total = _stats(mapping).to_frame("all").T
    return pd.concat([by_split, total]).rename_axis("split").reset_index()


# ---------------------------------------------------------------------------
# Kiểm tra khả năng xử lý tiếng Việt sau tokenization
# ---------------------------------------------------------------------------
def sanity_check_vietnamese(model: Word2Vec, df: pd.DataFrame) -> None:
    wv = model.wv
    vocab = list(wv.key_to_index)

    n_compound = sum("_" in w for w in vocab)
    print("\n[check] Kiểm tra tiếng Việt sau Tokenization")
    print(f"  - Từ ghép (chứa '_') trong vocab: {n_compound:,}/{len(vocab):,} "
          f"({n_compound / max(len(vocab), 1):.1%})")
    print(f"  - 15 từ phổ biến nhất: {vocab[:15]}")

    # Token chứa ký tự có dấu tiếng Việt được giữ nguyên (không bị lỗi encoding)
    sample_tokens = df.loc[df["tokens"].str.len() > 0, "token_list"].iloc[0][:12]
    print(f"  - Mẫu token (bài đầu tiên): {sample_tokens}")

    for w in SANITY_WORDS:
        if w in wv.key_to_index:
            sims = [(t, round(float(s), 3)) for t, s in wv.most_similar(w, topn=5)]
            print(f"  - Gần '{w}': {sims}")
        else:
            print(f"  - '{w}': không có trong vocab")

    empty_docs = int((df["token_list"].str.len() == 0).sum())
    print(f"  - Số bài đăng rỗng sau tokenization: {empty_docs}")


# ---------------------------------------------------------------------------
# Lưu / nạp
# ---------------------------------------------------------------------------
def save_artifacts(
    model: Word2Vec, X: np.ndarray, mapping: pd.DataFrame, oov_stats: pd.DataFrame
) -> None:
    VECTORIZER_DIR.mkdir(parents=True, exist_ok=True)
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    np.save(MATRIX_PATH, X)
    mapping.to_csv(MAPPING_PATH, index=False, encoding="utf-8-sig")
    oov_stats.to_csv(OOV_STATS_PATH, index=False, encoding="utf-8-sig")

    print("\n[save]")
    print(f"  - Model         -> {MODEL_PATH.relative_to(ROOT)}")
    print(f"  - Ma trận       -> {MATRIX_PATH.relative_to(ROOT)}  shape={X.shape}")
    print(f"  - Mapping       -> {MAPPING_PATH.relative_to(ROOT)}")
    print(f"  - Thống kê OOV  -> {OOV_STATS_PATH.relative_to(ROOT)}")


def load_word2vec_model(path: Path = MODEL_PATH) -> Word2Vec:
    """Nạp lại model đã lưu bằng joblib."""
    return joblib.load(path)


def transform_tokens(tokens: list[str], model: Word2Vec) -> np.ndarray:
    """Vector hóa một văn bản mới (đã tokenize) bằng model đã huấn luyện."""
    vec, _, _ = document_vector(tokens, model)
    return vec


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_data()
    print(f"[data] {len(df):,} bài đăng | split: {df['split'].value_counts().to_dict()}")

    train_sentences = df.loc[df["split"] == "train", "token_list"].tolist()
    model = train_word2vec(train_sentences)

    X, mapping = vectorize_documents(df, model)
    oov_stats = compute_oov_stats(mapping)

    print("\n[oov] Bảng thống kê OOV:")
    print(oov_stats.to_string(index=False))

    sanity_check_vietnamese(model, df)
    save_artifacts(model, X, mapping, oov_stats)


if __name__ == "__main__":
    main()