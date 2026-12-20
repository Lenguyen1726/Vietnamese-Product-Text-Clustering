"""Retrieval Top 5 bằng Cosine Similarity trên vector Word2Vec + cụm K-Means.

Cấu hình clustering được chọn (selection_candidates.csv, experiment T3):
    word2vec + kmeans, k = 6, seed = 0

Chức năng:
    - search_top5_global(...)     : Top 5 trên toàn bộ danh mục.
    - search_top5_in_cluster(...) : Top 5 trong cùng cụm với sản phẩm truy vấn.
    - Truy vấn bằng listing_id (dùng vector có sẵn) hoặc bằng văn bản mới
      (dùng model word2vec_skipgram.joblib + mean pooling).
    - Loại chính sản phẩm truy vấn và các biến thể gần trùng.
    - Xử lý: không đủ 5 sản phẩm, vector không hợp lệ, listing_id không tồn tại.
    - Mỗi kết quả trả về: thông tin sản phẩm, URL nguồn, cosine similarity.

Ví dụ:
    from src.retrieval.search import search_top5_global, search_top5_in_cluster
    resp = search_top5_in_cluster(query_id="ct136340983")
    print(resp.status, resp.results)

Chạy thử nghiệm trên dữ liệu thật (từ thư mục gốc dự án):
    python -m src.retrieval.search
"""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # cho phép chạy trực tiếp: python search.py
    sys.path.insert(0, str(ROOT))

from src.clustering.kmeans import fit_predict  # noqa: E402

# ---------------------------------------------------------------------------
# Đường dẫn
# ---------------------------------------------------------------------------
VECTOR_DIR = ROOT / "artifacts" / "vectors"
MATRIX_PATH = VECTOR_DIR / "X_word2vec.npy"
MAPPING_PATH = VECTOR_DIR / "word2vec_mapping.csv"
LISTINGS_PATH = ROOT / "data" / "processed" / "listings_clean.csv"
OUTPUT_DIR = ROOT / "artifacts" / f"retrieval_tv2_{datetime.now():%Y%m%d}"

# ---------------------------------------------------------------------------
# Cấu hình
# ---------------------------------------------------------------------------
# Cấu hình clustering được chọn (từ selection_candidates.csv)
SELECTED_VECTORIZATION = "word2vec"
SELECTED_ALGORITHM = "kmeans"
SELECTED_K = 6
SEED = 0

TOP_K = 5
DUP_JACCARD = 0.85       # Jaccard trên tập token >= ngưỡng này -> coi là biến thể gần trùng
DROP_SAME_TITLE = True   # cùng tiêu đề (đã chuẩn hóa) và cùng nhóm hàng -> gần trùng

RESULT_COLUMNS = [
    "rank", "listing_id", "product_name", "category_group",
    "cluster_id", "url", "cosine_similarity",
]


# ---------------------------------------------------------------------------
# Kiểu dữ liệu trả về
# ---------------------------------------------------------------------------
@dataclass
class SearchResponse:
    method: str                    # "global" | "cluster"
    query_id: Optional[str]        # None nếu truy vấn bằng văn bản
    query_cluster: Optional[int]
    status: str                    # ok | fewer_than_k | invalid_query | unknown_query
    message: str
    n_excluded_duplicates: int     # số ứng viên gần trùng bị loại khi duyệt xếp hạng
    results: pd.DataFrame          # các cột trong RESULT_COLUMNS


def _norm_title(text) -> str:
    """Chuẩn hóa tiêu đề để so sánh: NFC, chữ thường, bỏ ký tự đặc biệt."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\W+", " ", text).strip()


def tokenize_query(text: str) -> list[str]:
    """Tách từ văn bản truy vấn bằng PyVi (từ ghép nối bằng '_'), giống bước tokenization của dữ liệu."""
    try:
        from pyvi import ViTokenizer
    except ImportError as exc:
        raise ImportError("Thiếu PyVi để tách từ tiếng Việt. Cài bằng: pip install pyvi") from exc
    return ViTokenizer.tokenize(text.lower()).split()


# ---------------------------------------------------------------------------
# Chỉ mục tìm kiếm
# ---------------------------------------------------------------------------
class RetrievalIndex:
    """Nạp vector, thông tin sản phẩm và nhãn cụm một lần, rồi tìm kiếm nhiều lần."""

    def __init__(
        self,
        k: int = SELECTED_K,
        seed: int = SEED,
        dup_jaccard: float = DUP_JACCARD,
        drop_same_title: bool = DROP_SAME_TITLE,
    ) -> None:
        self.k, self.seed = k, seed
        self.dup_jaccard, self.drop_same_title = dup_jaccard, drop_same_title
        self._w2v = None  # model Word2Vec, chỉ nạp khi có truy vấn bằng văn bản

        X = np.load(MATRIX_PATH)
        mapping = pd.read_csv(MAPPING_PATH, encoding="utf-8-sig")
        listings = pd.read_csv(LISTINGS_PATH, encoding="utf-8-sig")

        if X.ndim != 2 or X.shape[0] != len(mapping):
            raise ValueError(f"X có shape {X.shape} nhưng mapping có {len(mapping)} dòng.")
        mapping["listing_id"] = mapping["listing_id"].astype(str)
        listings["listing_id"] = listings["listing_id"].astype(str)
        if mapping["listing_id"].duplicated().any() or listings["listing_id"].duplicated().any():
            raise ValueError("listing_id trùng lặp.")
        if "row_index" in mapping and not np.array_equal(pd.to_numeric(mapping["row_index"]).to_numpy(), np.arange(len(mapping))):
            raise ValueError("Mapping không đúng thứ tự row_index.")
        missing = ~mapping["listing_id"].isin(listings["listing_id"])
        if missing.any():
            raise ValueError(f"{int(missing.sum())} listing_id trong mapping không có trong listings_clean.csv")

        # --- thông tin sản phẩm, xếp đúng thứ tự dòng của ma trận ---
        info = (
            listings.drop_duplicates("listing_id")
            .set_index("listing_id")
            .reindex(mapping["listing_id"])
        )
        self.ids = mapping["listing_id"].to_numpy()
        self.id_to_idx = {lid: i for i, lid in enumerate(self.ids)}
        self.names = info["product_name"].fillna("").astype(str).to_numpy()
        self.groups = info["category_group"].fillna("").astype(str).to_numpy()
        self.urls = info["url"].fillna("").astype(str).to_numpy()
        self.titles = np.array([_norm_title(t) for t in self.names], dtype=object)
        self.token_sets = [frozenset(str(t).split()) for t in info["tokens"].fillna("")]

        # --- vector hợp lệ: hữu hạn và khác 0 ---
        finite = np.isfinite(X).all(axis=1)
        norms = np.linalg.norm(np.nan_to_num(X), axis=1)
        self.valid = finite & (norms > 0)
        self.Xn = np.zeros(X.shape, dtype=np.float32)
        self.Xn[self.valid] = normalize(X[self.valid], norm="l2", axis=1)

        # --- nhãn cụm: K-Means k=6, seed=0 qua fit_predict của kmeans.py ---
        self.labels = np.full(len(self.ids), -1, dtype=int)
        splits = pd.read_csv(ROOT / "data/processed/splits.csv", dtype={"listing_id": str})
        if splits.listing_id.duplicated().any():
            raise ValueError("Split có listing_id trùng.")
        split = splits.set_index("listing_id")["split"].reindex(self.ids)
        if split.isna().any():
            raise ValueError("Thiếu split cho listing_id.")
        if not split.isin(["train", "dev", "test"]).all():
            raise ValueError("Split không hợp lệ.")
        self.splits = split.to_numpy()
        self.train_mask = split.eq("train").to_numpy()
        train = self.valid & self.train_mask
        self.labels[train] = fit_predict(self.Xn[train], n_clusters=k, random_state=seed)
        if len(np.unique(self.labels[train])) != k:
            raise ValueError("Số cụm Train không bằng K.")
        self.centroids = np.vstack([self.Xn[train & (self.labels == c)].mean(axis=0) for c in range(k)])
        # Dev/Test are assigned to frozen Train centroids, never fitted.
        outside = self.valid & ~train
        self.labels[outside] = np.argmin(((self.Xn[outside, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=2), axis=1)

    # ----- tiện ích -----
    def _assign_cluster(self, q_vec: np.ndarray) -> int:
        """Gán cụm gần nhất (khoảng cách Euclid tới tâm cụm) cho vector truy vấn mới."""
        return int(np.argmin(((self.centroids - q_vec) ** 2).sum(axis=1)))

    def _text_vector(self, tokens: list[str]) -> Optional[np.ndarray]:
        """Vector truy vấn từ văn bản (mean pooling bằng model Word2Vec). None nếu không có từ nào trong vocab."""
        from src.vectorization.word2vec import document_vector, load_word2vec_model

        if self._w2v is None:
            self._w2v = load_word2vec_model()
        vec, _, n_in_vocab = document_vector(tokens, self._w2v)
        if n_in_vocab == 0 or not np.isfinite(vec).all() or np.linalg.norm(vec) == 0:
            return None
        return normalize(vec.reshape(1, -1), norm="l2")[0].astype(np.float32)

    def _is_near_duplicate(self, q_idx: Optional[int], q_tokens: frozenset, i: int) -> bool:
        """Ứng viên i có phải chính sản phẩm truy vấn hoặc biến thể gần trùng không."""
        if q_idx is not None:
            if i == q_idx:
                return True
            if self.urls[i] and self.urls[i] == self.urls[q_idx]:
                return True
            if (
                self.drop_same_title
                and self.titles[i]
                and self.titles[i] == self.titles[q_idx]
                and self.groups[i] == self.groups[q_idx]
            ):
                return True
        cand = self.token_sets[i]
        if q_tokens and cand:
            union = len(q_tokens | cand)
            if union and len(q_tokens & cand) / union >= self.dup_jaccard:
                return True
        return False

    def _response(self, method, query_id, query_cluster, status, message, n_dup=0, results=None):
        if results is None:
            results = pd.DataFrame(columns=RESULT_COLUMNS)
        return SearchResponse(method, query_id, query_cluster, status, message, n_dup, results)

    # ----- tìm kiếm -----
    def search(
        self,
        mode: str,
        query_id: Optional[str] = None,
        query_text: Optional[str] = None,
        top_k: int = TOP_K,
    ) -> SearchResponse:
        """Tìm Top-k bằng cosine similarity.

        mode      : "global" (toàn danh mục) hoặc "cluster" (cùng cụm với truy vấn).
        query_id  : listing_id của sản phẩm truy vấn (dùng vector có sẵn).
        query_text: văn bản truy vấn mới (tách từ bằng PyVi, vector hóa bằng model Word2Vec).
        """
        if not isinstance(top_k, (int, np.integer)) or top_k < 1:
            raise ValueError("top_k phải là số nguyên dương.")
        if mode not in ("global", "cluster"):
            raise ValueError("mode phải là 'global' hoặc 'cluster'.")
        if (query_id is None) == (query_text is None):
            raise ValueError("Truyền đúng một trong hai: query_id hoặc query_text.")

        q_idx: Optional[int] = None
        if query_id is not None:
            q_idx = self.id_to_idx.get(str(query_id))
            if q_idx is None:
                return self._response(mode, query_id, None, "unknown_query",
                                      f"Không tìm thấy listing_id '{query_id}'.")
            if not self.valid[q_idx]:
                return self._response(mode, query_id, None, "invalid_query",
                                      f"Vector của '{query_id}' rỗng hoặc không hợp lệ.")
            q_vec = self.Xn[q_idx]
            q_cluster = int(self.labels[q_idx])
            q_tokens = self.token_sets[q_idx]
        else:
            tokens = tokenize_query(query_text)
            q_vec = self._text_vector(tokens)
            if q_vec is None:
                return self._response(mode, None, None, "invalid_query",
                                      "Văn bản truy vấn không có từ nào trong từ điển Word2Vec.")
            q_cluster = self._assign_cluster(q_vec)
            q_tokens = frozenset(tokens)

        # --- cosine similarity (vector đã chuẩn hóa L2 nên tích vô hướng = cosine) ---
        sims = (self.Xn @ q_vec).astype(np.float64)
        allowed = self.valid & self.train_mask
        if q_idx is not None:
            allowed[q_idx] = False
        if mode == "cluster":
            allowed &= self.labels == q_cluster
        n_allowed = int(allowed.sum())
        sims[~allowed] = -np.inf
        order = np.argsort(-sims, kind="stable")[:n_allowed]

        # --- duyệt theo thứ tự giảm dần, bỏ qua biến thể gần trùng ---
        picked: list[int] = []
        n_dup = 0
        for i in order:
            i = int(i)
            if self._is_near_duplicate(q_idx, q_tokens, i):
                n_dup += 1
                continue
            picked.append(i)
            if len(picked) == top_k:
                break

        idx = np.asarray(picked, dtype=int)
        results = pd.DataFrame({
            "rank": np.arange(1, len(idx) + 1),
            "listing_id": self.ids[idx],
            "product_name": self.names[idx],
            "category_group": self.groups[idx],
            "cluster_id": self.labels[idx],
            "url": self.urls[idx],
            "cosine_similarity": np.clip(sims[idx], -1.0, 1.0),
        })[RESULT_COLUMNS]

        if len(picked) == top_k:
            status, message = "ok", ""
        else:
            status = "fewer_than_k"
            message = (
                f"Chỉ có {len(picked)}/{top_k} sản phẩm hợp lệ ({mode}, cụm {q_cluster}): "
                f"{n_allowed} ứng viên, loại {n_dup} biến thể gần trùng."
            )
        return SearchResponse(mode, query_id, q_cluster, status, message, n_dup, results)


@lru_cache(maxsize=1)
def get_index() -> RetrievalIndex:
    """Chỉ mục mặc định (word2vec, kmeans, k=6, seed=0), nạp một lần."""
    return RetrievalIndex()


# ---------------------------------------------------------------------------
# Hai hàm tìm kiếm chính
# ---------------------------------------------------------------------------
def search_top5_global(
    query_id: Optional[str] = None,
    query_text: Optional[str] = None,
    index: Optional[RetrievalIndex] = None,
    top_k: int = TOP_K,
) -> SearchResponse:
    """Top 5 sản phẩm giống nhất trên toàn danh mục Train."""
    return (index or get_index()).search("global", query_id, query_text, top_k)


def search_top5_in_cluster(
    query_id: Optional[str] = None,
    query_text: Optional[str] = None,
    index: Optional[RetrievalIndex] = None,
    top_k: int = TOP_K,
) -> SearchResponse:
    """Top 5 sản phẩm giống nhất trong CÙNG CỤM với sản phẩm truy vấn."""
    return (index or get_index()).search("cluster", query_id, query_text, top_k)


# ---------------------------------------------------------------------------
# Thử nghiệm trên dữ liệu thật
# ---------------------------------------------------------------------------
def _precision(df: pd.DataFrame, category: str) -> float:
    """Tỷ lệ kết quả cùng category_group với truy vấn (độ liên quan thay thế)."""
    return float((df["category_group"] == category).mean()) if len(df) else np.nan


def run_retrieval_experiment(index: RetrievalIndex, top_k: int = TOP_K, *, query_split="dev", allow_test=False):
    """Dùng truy vấn Dev mặc định, ứng viên chỉ thuộc Train."""
    if query_split not in ("dev", "test") or (query_split == "test" and not allow_test):
        raise ValueError("Chỉ đánh giá Dev mặc định; Test cần cho phép rõ ràng.")
    long_frames, rows = [], []
    for q in np.flatnonzero(index.valid & (index.splits == query_split)):
        qid, qcat, qcluster = index.ids[q], index.groups[q], int(index.labels[q])
        resp = {m: index.search(m, query_id=qid, top_k=top_k) for m in ("global", "cluster")}

        for m, r in resp.items():
            long_frames.append(
                r.results.assign(method=m, query_id=qid, query_category=qcat,
                                 query_cluster=qcluster, status=r.status)
            )
        g, c = resp["global"].results, resp["cluster"].results
        row = {
            "query_id": qid,
            "query_category": qcat,
            "query_cluster": qcluster,
            "overlap": len(set(g["listing_id"]) & set(c["listing_id"])) / top_k,
            "global_in_query_cluster": float((g["cluster_id"] == qcluster).mean()) if len(g) else np.nan,
        }
        for m, df in (("global", g), ("cluster", c)):
            row[f"{m}_n"] = len(df)
            row[f"{m}_mean_cosine"] = float(df["cosine_similarity"].mean()) if len(df) else np.nan
            row[f"{m}_top1_cosine"] = float(df["cosine_similarity"].iloc[0]) if len(df) else np.nan
            row[f"{m}_precision"] = _precision(df, qcat)
            row[f"{m}_dups"] = resp[m].n_excluded_duplicates
        rows.append(row)

    if not rows:
        raise ValueError("Không có truy vấn hợp lệ.")
    per_query = pd.DataFrame(rows)
    results = pd.concat(long_frames, ignore_index=True)
    results["cosine_similarity"] = results["cosine_similarity"].round(6)
    results = results[["method", "query_id", "query_category", "query_cluster", "status"] + RESULT_COLUMNS]

    comparison = pd.DataFrame([
        {
            "method": m,
            "n_queries": len(per_query),
            "mean_cosine_top5": per_query[f"{m}_mean_cosine"].mean(),
            "mean_top1_cosine": per_query[f"{m}_top1_cosine"].mean(),
            "precision_same_category": per_query[f"{m}_precision"].mean(),
            "mean_n_returned": per_query[f"{m}_n"].mean(),
            "pct_queries_fewer_than_k": (per_query[f"{m}_n"] < top_k).mean(),
            "mean_excluded_duplicates": per_query[f"{m}_dups"].mean(),
            "overlap_global_vs_cluster": per_query["overlap"].mean(),
            "results_in_query_cluster": per_query["global_in_query_cluster"].mean() if m == "global" else 1.0,
        }
        for m in ("global", "cluster")
    ])

    by_category = (
        per_query.groupby("query_category")
        .agg(
            n_queries=("query_id", "size"),
            global_precision=("global_precision", "mean"),
            cluster_precision=("cluster_precision", "mean"),
            global_mean_cosine=("global_mean_cosine", "mean"),
            cluster_mean_cosine=("cluster_mean_cosine", "mean"),
            overlap=("overlap", "mean"),
        )
        .reset_index()
    )
    return results, comparison, by_category


def run_sanity_checks(index: RetrievalIndex) -> pd.DataFrame:
    """Kiểm tra các trường hợp biên: tự loại trừ, gần trùng, không đủ 5, vector không hợp lệ."""
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    q = int(np.flatnonzero(index.valid)[0])
    qid = index.ids[q]
    g, c = index.search("global", query_id=qid), index.search("cluster", query_id=qid)

    returned = set(g.results["listing_id"]) | set(c.results["listing_id"])
    add("không trả về chính sản phẩm truy vấn", qid not in returned)
    add("ứng viên chỉ thuộc Train", all(index.train_mask[index.id_to_idx[lid]] for lid in returned))
    add("không còn biến thể gần trùng trong kết quả", not any(
        index._is_near_duplicate(q, index.token_sets[q], index.id_to_idx[lid]) for lid in returned
    ))
    add("kết quả Cluster cùng cụm với truy vấn", bool((c.results["cluster_id"] == c.query_cluster).all()))
    add("cosine sắp xếp giảm dần", bool(
        g.results["cosine_similarity"].is_monotonic_decreasing
        and c.results["cosine_similarity"].is_monotonic_decreasing
    ))
    add("toàn danh mục trả đủ Top 5", len(g.results) == TOP_K and g.status == "ok")

    # --- cụm nhỏ hơn top_k -> không đủ sản phẩm ---
    sizes = np.bincount(index.labels[index.valid & index.train_mask], minlength=index.k)
    smallest = int(np.argmin(sizes))
    q_small = int(np.flatnonzero(index.labels == smallest)[0])
    r = index.search("cluster", query_id=index.ids[q_small], top_k=int(sizes[smallest]) + TOP_K)
    add("yêu cầu nhiều hơn số sản phẩm trong cụm -> fewer_than_k",
        r.status == "fewer_than_k" and len(r.results) < sizes[smallest] + TOP_K, r.message)

    # --- vector không hợp lệ / id không tồn tại ---
    backup = index.valid[q]
    index.valid[q] = False
    r = index.search("global", query_id=qid)
    index.valid[q] = backup
    add("vector truy vấn không hợp lệ -> invalid_query", r.status == "invalid_query", r.message)
    add("listing_id không tồn tại -> unknown_query",
        index.search("global", query_id="__khong_ton_tai__").status == "unknown_query")

    # --- truy vấn bằng văn bản qua model Word2Vec (joblib) ---
    try:
        r = index.search("global", query_text="laptop dell core i5 ram 8gb")
        add("truy vấn văn bản trả đủ Top 5", r.status == "ok",
            f"cụm truy vấn = {r.query_cluster}")
        r = index.search("global", query_text="zzzqqq xxxyyy")
        add("văn bản toàn từ ngoài từ điển -> invalid_query", r.status == "invalid_query", r.message)
    except (ImportError, FileNotFoundError) as exc:
        add("truy vấn bằng văn bản", False, f"bỏ qua: {exc}")

    return pd.DataFrame(checks)


def _print_example(index: RetrievalIndex, qid: str) -> None:
    q = index.id_to_idx[qid]
    print(f"\n[ví dụ] Truy vấn: {qid} | {index.names[q][:70]} | {index.groups[q]} | cụm {index.labels[q]}")
    for mode, title in (("global", "Top 5 toàn danh mục"), ("cluster", "Top 5 trong cụm")):
        r = index.search(mode, query_id=qid)
        print(f"  -- {title} ({r.status})")
        view = r.results.assign(
            product_name=r.results["product_name"].str.slice(0, 45),
            cosine_similarity=r.results["cosine_similarity"].round(4),
        )
        print(view.drop(columns="url").to_string(index=False))


def main() -> None:
    index = RetrievalIndex()
    n, n_valid = len(index.ids), int(index.valid.sum())
    sizes = np.bincount(index.labels[index.valid & index.train_mask], minlength=index.k)
    print(f"[index] {SELECTED_VECTORIZATION} + {SELECTED_ALGORITHM} k={index.k} seed={index.seed}")
    print(f"[index] {n:,} sản phẩm | vector hợp lệ: {n_valid:,} | kích thước cụm: {sizes.tolist()}")

    _print_example(index, index.ids[int(np.flatnonzero(index.valid)[0])])

    results, comparison, by_category = run_retrieval_experiment(index)
    checks = run_sanity_checks(index)

    print("\n[so sánh hai phương pháp]")
    print(comparison.set_index("method").round(4).T.to_string())
    print("\n[theo nhóm hàng]")
    print(by_category.round(4).to_string(index=False))
    print("\n[kiểm tra trường hợp biên]")
    print(checks.to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "retrieval_top5_results.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(OUTPUT_DIR / "retrieval_method_comparison.csv", index=False, encoding="utf-8-sig")
    by_category.to_csv(OUTPUT_DIR / "retrieval_by_category.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(OUTPUT_DIR / "retrieval_sanity_checks.csv", index=False, encoding="utf-8-sig")
    print(f"\n[save] {OUTPUT_DIR.relative_to(ROOT)}  ({len(results):,} dòng kết quả)")


if __name__ == "__main__":
    main()