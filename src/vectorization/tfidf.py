# TF-IDF Unigram và Bigram. Chỉ fit trên Train để không rò rỉ dữ liệu.
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.utils.io import save_csv


def build_vectorizer(ngram_range):
    # văn bản đã tách từ sẵn nên chỉ cần cắt theo khoảng trắng
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                           ngram_range=ngram_range, min_df=2, max_df=0.8,
                           max_features=20000, sublinear_tf=True)


def build_vector_index(df, splits, X):
    """Bảng mapping thống nhất (vector_index.csv): dòng i của bảng = dòng i của ma trận.
    Cột: row_index, listing_id, split, category_group, product_name, is_valid, invalid_reason."""
    nonzero = np.asarray(X.getnnz(axis=1)).ravel() > 0
    index = splits[["listing_id", "split", "category_group"]].copy().reset_index(drop=True)
    index.insert(0, "row_index", np.arange(len(index), dtype=int))
    index["product_name"] = df["product_name"].values
    index["is_valid"] = nonzero
    index["invalid_reason"] = np.where(nonzero, "", "zero_vector")
    return index


def make_tfidf(df, splits):
    """df và splits phải cùng thứ tự dòng. Trả về (X, vectorizer, vector_index)."""
    df = df.reset_index(drop=True)
    splits = splits.reset_index(drop=True)
    if len(df) != len(splits) or list(df["listing_id"].astype(str)) != list(splits["listing_id"].astype(str)):
        raise ValueError("df và splits không cùng listing_id/thứ tự dòng.")
    config.VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    config.VECTORIZER_DIR.mkdir(parents=True, exist_ok=True)
    tokens = df["tokens"].fillna("").astype(str)
    train_mask = (splits["split"] == "train").values
    if not train_mask.any():
        raise ValueError("Không có dòng Train để fit TF-IDF.")
    train = tokens[train_mask]

    vec = build_vectorizer((1, 2))
    vec.fit(train)
    X = vec.transform(tokens).tocsr()
    sparse.save_npz(config.X_TFIDF, X)
    joblib.dump(vec, config.VECTORIZER)

    index = build_vector_index(df, splits, X)
    save_csv(index, config.VECTOR_INDEX)
    print(f"TF-IDF Unigram + Bigram: {X.shape} | fit trên {len(train)} bài Train | "
          f"vector 0: {int((~index['is_valid']).sum())}")
    return X, vec, index


def load_tfidf():
    """Nạp lại ma trận, vectorizer và vector_index đã lưu."""
    from src.utils.io import read_csv
    return sparse.load_npz(config.X_TFIDF), joblib.load(config.VECTORIZER), read_csv(config.VECTOR_INDEX)


def transform_tokens(texts, vectorizer=None):
    """Vector hóa văn bản mới (đã tách từ, các từ cách nhau bằng khoảng trắng)."""
    vectorizer = vectorizer or joblib.load(config.VECTORIZER)
    return vectorizer.transform([str(t) for t in texts])


def vocab_coverage_with_word2vec(vectorizer, w2v_model):
    """Mức tương thích TF-IDF với Word2Vec: tỉ lệ từ đơn trong từ vựng TF-IDF có trong từ vựng Word2Vec.
    Cả hai dùng chung cột tokens nên từ vựng phải giao nhau lớn."""
    unigrams = [t for t in vectorizer.get_feature_names_out() if " " not in t]
    w2v_vocab = w2v_model.wv.key_to_index
    hit = sum(t in w2v_vocab for t in unigrams)
    return {"tfidf_unigrams": len(unigrams), "in_word2vec_vocab": hit,
            "coverage": round(hit / len(unigrams), 4) if unigrams else 0.0}


def add_validity_columns(index, validity):
    """Thêm cột hợp lệ của từng phương pháp vào vector_index.csv.
    validity = {"word2vec": mảng bool, "phobert": mảng bool}; phương pháp chưa có thì để trống (NA).
    is_valid giữ nguyên nghĩa: vector TF-IDF của dòng đó hợp lệ."""
    index = index.copy()
    for name in ("word2vec", "phobert"):
        values = validity.get(name)
        index[f"valid_{name}"] = pd.array(values, dtype="boolean") if values is not None else pd.array([pd.NA] * len(index), dtype="boolean")
    index["valid_all"] = index[["is_valid", "valid_word2vec", "valid_phobert"]].fillna(True).all(axis=1)
    return index
