"""K-Means cho 3 loại vector bài đăng: TF-IDF, Word2Vec, PhoBERT.

Có 2 cách dùng:
    1. fit_predict(X, n_clusters, random_state=0): Runner gọi từng K và seed.
       Hàm này KHÔNG tự chọn K, chỉ chạy đúng K được truyền vào.
    2. run_kmeans_tfidf / run_kmeans_word2vec / run_kmeans_phobert:
       chạy K-Means với MỌI k = 2..10 cho một loại vector, xuất nhãn của
       tất cả các k vào kmeans_labels.csv (3 vector x 9 k = 27 run).
       Bảng khảo sát vẫn chỉ ra k tối ưu theo silhouette trên dev.

Chạy từ thư mục gốc dự án:
    python -m src.clustering.kmeans
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # cho phép chạy trực tiếp: python kmeans.py
    sys.path.insert(0, str(ROOT))

from src.evaluation.clustering_metrics import compute_clustering_metrics  # noqa: E402

# ---------------------------------------------------------------------------
# Đường dẫn
# ---------------------------------------------------------------------------
VECTOR_DIR = ROOT / "artifacts" / "vectors"
SPLITS_PATH = ROOT / "data" / "processed" / "splits.csv"

LABELS_PATH = VECTOR_DIR / "kmeans_labels.csv"
SURVEY_PATH = VECTOR_DIR / "kmeans_k_survey.csv"

# loại vector -> (file ma trận, file mapping)
VECTOR_FILES = {
    "tfidf": ("X_tfidf.npz", "vector_index.csv"),
    "word2vec": ("X_word2vec.npy", "word2vec_mapping.csv"),
    "phobert": ("X_phobert.npy", "phobert_mapping.csv"),
}

# ---------------------------------------------------------------------------
# Cấu hình
# ---------------------------------------------------------------------------
SEED = 0
K_VALUES = range(2, 11)      # khảo sát và xuất nhãn cho k = 2..10
MIN_CLUSTER_FRAC = 0.02      # cụm trên dev nhỏ hơn 2% số mẫu bị coi là không hợp lệ

_BASE_PARAMS = dict(init="k-means++", n_init=20, max_iter=300, tol=1e-4)
# Mỗi loại vector một bộ tham số riêng, có thể tinh chỉnh độc lập.
KMEANS_PARAMS = {
    "tfidf": dict(_BASE_PARAMS),
    "word2vec": dict(_BASE_PARAMS),
    "phobert": dict(_BASE_PARAMS),
}


@dataclass
class KMeansResult:
    vectorization: str
    best_k: int            # k tối ưu theo silhouette dev (chỉ để tham khảo)
    survey: pd.DataFrame   # bảng chỉ số cho từng k
    labels: pd.DataFrame   # nhãn cụm (train + dev) của TẤT CẢ các k đã chạy


# ---------------------------------------------------------------------------
# fit_predict: hàm để Runner gọi từng K và seed
# ---------------------------------------------------------------------------
def _fit_kmeans(X, n_clusters: int, random_state: int, params: dict,
                normalize_input: bool = True) -> KMeans:
    """Fit K-Means trên X. Dùng chung cho fit_predict và pipeline."""
    n_samples = X.shape[0]
    if getattr(X, "ndim", None) != 2:
        raise ValueError("X phải là ma trận 2 chiều.")
    if not 2 <= n_clusters < n_samples:
        raise ValueError(f"n_clusters phải thỏa 2 <= n_clusters < số mẫu ({n_samples}), nhận được {n_clusters}.")
    X_fit = normalize(X, norm="l2", axis=1, copy=True) if normalize_input else X
    return KMeans(n_clusters=n_clusters, random_state=random_state, **params).fit(X_fit)


def fit_predict(X, n_clusters: int, random_state: int = 0) -> np.ndarray:
    """Chạy K-Means với đúng n_clusters và random_state được truyền vào.

    Không tự chọn K: Runner quyết định K và seed, hàm chỉ fit và trả nhãn.

    Args:
        X: ma trận (n_samples, n_features), dense hoặc scipy sparse.
        n_clusters: số cụm K.
        random_state: seed.

    Returns:
        np.ndarray shape (n_samples,): cluster_id của từng dòng trong X.
    """
    model = _fit_kmeans(X, n_clusters, random_state, _BASE_PARAMS)
    return model.labels_.astype(int)


# ---------------------------------------------------------------------------
# Nạp và kiểm tra dữ liệu
# ---------------------------------------------------------------------------
def load_vectors(name: str):
    """Nạp ma trận + listing_id của một loại vector, kèm kiểm tra."""
    matrix_file, mapping_file = VECTOR_FILES[name]
    matrix_path, mapping_path = VECTOR_DIR / matrix_file, VECTOR_DIR / mapping_file

    X = sparse.load_npz(matrix_path).tocsr() if matrix_path.suffix == ".npz" else np.load(matrix_path)
    mapping = pd.read_csv(mapping_path, encoding="utf-8-sig")

    if "listing_id" not in mapping.columns:
        raise KeyError(f"{mapping_file} không có cột 'listing_id'. Các cột hiện có: {list(mapping.columns)}")
    ids = mapping["listing_id"].astype(str).to_numpy()

    # --- kiểm tra kích thước và thứ tự ---
    if X.ndim != 2 or X.shape[0] != len(ids):
        raise ValueError(f"[{name}] X có shape {X.shape} nhưng mapping có {len(ids)} dòng.")
    if len(set(ids)) != len(ids):
        raise ValueError(f"[{name}] listing_id bị trùng trong {mapping_file}.")
    if "row_index" in mapping.columns and not np.array_equal(mapping["row_index"].to_numpy(), np.arange(len(ids))):
        raise ValueError(f"[{name}] cột row_index trong {mapping_file} không khớp thứ tự dòng của ma trận.")

    # --- kiểm tra giá trị ---
    data = X.data if sparse.issparse(X) else X
    if not np.isfinite(data).all():
        raise ValueError(f"[{name}] ma trận chứa NaN/Inf.")
    if sparse.issparse(X):
        zero_rows = np.flatnonzero(X.getnnz(axis=1) == 0)
    else:
        zero_rows = np.flatnonzero(np.linalg.norm(X, axis=1) == 0)
    if len(zero_rows):
        raise ValueError(f"[{name}] có {len(zero_rows)} vector bằng 0 (ví dụ hàng {zero_rows[:5].tolist()}); "
                         "độ đo cosine không tính được.")

    print(f"[{name}] shape={X.shape} | {'sparse' if sparse.issparse(X) else 'dense'} | listing_id hợp lệ")
    return X, ids


def load_splits() -> pd.Series:
    splits = pd.read_csv(SPLITS_PATH, encoding="utf-8-sig")
    splits["listing_id"] = splits["listing_id"].astype(str)
    return splits.set_index("listing_id")["split"]


def split_matrix(X, ids: np.ndarray, split_by_id: pd.Series):
    """Tách ma trận thành train / dev theo splits.csv (giữ nguyên thứ tự gốc)."""
    split = split_by_id.reindex(ids)
    if split.isna().any():
        raise ValueError(f"{int(split.isna().sum())} listing_id không có trong splits.csv")
    split = split.to_numpy()
    tr, dev = np.flatnonzero(split == "train"), np.flatnonzero(split == "dev")
    return X[tr], ids[tr], X[dev], ids[dev]


# ---------------------------------------------------------------------------
# Khảo sát k
# ---------------------------------------------------------------------------
def _survey_row(name, k, model, X_tr, lab_tr, X_dev, lab_dev) -> dict:
    m_tr = compute_clustering_metrics(X_tr, lab_tr)
    m_dev = compute_clustering_metrics(X_dev, lab_dev)
    min_size = max(2, int(np.ceil(MIN_CLUSTER_FRAC * len(lab_dev))))
    valid = (
        m_tr["status"] == "ok"
        and m_dev["status"] == "ok"
        and m_dev["n_clusters"] == k                 # dev phải phủ đủ k cụm
        and m_dev["min_cluster_size"] >= min_size    # không có cụm quá nhỏ
    )
    return {
        "vectorization": name,
        "k": k,
        "inertia": float(model.inertia_),
        "train_silhouette": m_tr["silhouette_cosine"],
        "train_compactness": m_tr["compactness_cosine"],
        "train_separation": m_tr["separation_cosine"],
        "dev_silhouette": m_dev["silhouette_cosine"],
        "dev_compactness": m_dev["compactness_cosine"],
        "dev_separation": m_dev["separation_cosine"],
        "dev_negative_silhouette_rate": m_dev["negative_silhouette_rate"],
        "dev_min_cluster_size": m_dev["min_cluster_size"],
        "valid": bool(valid),
    }


def select_best_k(survey: pd.DataFrame) -> int:
    """Chọn k có silhouette cosine trên dev cao nhất trong các k hợp lệ.

    Nếu hòa thì lấy k nhỏ hơn. Nếu không k nào hợp lệ thì xét tất cả k.
    Chỉ dùng để tham khảo: nhãn của mọi k vẫn được xuất ra.
    """
    candidates = survey[survey["valid"]]
    if candidates.empty:
        candidates = survey
    candidates = candidates.sort_values("k")
    return int(candidates.loc[candidates["dev_silhouette"].idxmax(), "k"])


def _labels_frame(name, k, ids_tr, lab_tr, ids_dev, lab_dev) -> pd.DataFrame:
    run_id = f"{name}_kmeans_k{k}"
    frames = [
        pd.DataFrame({
            "run_id": run_id,
            "listing_id": ids,
            "split": split,
            "vectorization": name,
            "algorithm": "kmeans",
            "k": k,
            "seed": SEED,
            "cluster_id": np.asarray(labels).astype(int),
        })
        for split, ids, labels in (("train", ids_tr, lab_tr), ("dev", ids_dev, lab_dev))
    ]
    return pd.concat(frames, ignore_index=True)


def _run_kmeans(name: str, k: int | None = None, k_values=K_VALUES) -> KMeansResult:
    """Chạy K-Means cho một loại vector.

    k=None  -> chạy mọi k trong k_values (mặc định 2..10), xuất nhãn của tất cả.
    k=<int> -> chỉ chạy đúng k đó.
    """
    X, ids = load_vectors(name)
    X = normalize(X, norm="l2", axis=1, copy=True)  # chuẩn hóa một lần duy nhất
    X_tr, ids_tr, X_dev, ids_dev = split_matrix(X, ids, load_splits())
    print(f"[{name}] train={X_tr.shape[0]} | dev={X_dev.shape[0]}")

    ks = [k] if k is not None else list(k_values)
    rows, label_frames = [], []
    for kk in ks:
        model = _fit_kmeans(X_tr, kk, SEED, KMEANS_PARAMS[name], normalize_input=False)
        lab_tr = model.labels_
        lab_dev = model.predict(X_dev)
        rows.append(_survey_row(name, kk, model, X_tr, lab_tr, X_dev, lab_dev))
        label_frames.append(_labels_frame(name, kk, ids_tr, lab_tr, ids_dev, lab_dev))

    survey = pd.DataFrame(rows)
    labels = pd.concat(label_frames, ignore_index=True)
    best_k = k if k is not None else select_best_k(survey)

    print(f"[{name}] đã chạy k = {ks} | k tối ưu theo silhouette dev = {best_k}")
    print(survey.drop(columns="vectorization").round(4).to_string(index=False), "\n")
    return KMeansResult(name, best_k, survey, labels)


# ---------------------------------------------------------------------------
# Mỗi loại vector một hàm
# ---------------------------------------------------------------------------
def run_kmeans_tfidf(k: int | None = None, k_values=K_VALUES) -> KMeansResult:
    """K-Means cho vector TF-IDF (ma trận thưa, chuẩn hóa L2)."""
    return _run_kmeans("tfidf", k, k_values)


def run_kmeans_word2vec(k: int | None = None, k_values=K_VALUES) -> KMeansResult:
    """K-Means cho vector Word2Vec (trung bình embedding, chuẩn hóa L2)."""
    return _run_kmeans("word2vec", k, k_values)


def run_kmeans_phobert(k: int | None = None, k_values=K_VALUES) -> KMeansResult:
    """K-Means cho vector PhoBERT (embedding 768 chiều, chuẩn hóa L2)."""
    return _run_kmeans("phobert", k, k_values)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    results = [run_kmeans_tfidf(), run_kmeans_word2vec(), run_kmeans_phobert()]

    labels = pd.concat([r.labels for r in results], ignore_index=True)
    survey = pd.concat([r.survey for r in results], ignore_index=True)

    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    labels.to_csv(LABELS_PATH, index=False, encoding="utf-8")
    survey.to_csv(SURVEY_PATH, index=False, encoding="utf-8")

    n_runs = labels["run_id"].nunique()
    print("[summary] k tối ưu (tham khảo):", {r.vectorization: r.best_k for r in results})
    print(f"[save] {LABELS_PATH.relative_to(ROOT)}  ({len(labels):,} dòng, {n_runs} run)")
    print(f"[save] {SURVEY_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()