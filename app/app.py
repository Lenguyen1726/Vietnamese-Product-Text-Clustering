"""Ứng dụng desktop (Tkinter) – Phân cụm bài đăng / comment sản phẩm tiếng Việt.

Thiết kế mới
------------
* Hai nguồn dữ liệu độc lập: "Dữ liệu mẫu" (data/processed/listings_clean.csv) và
  "Dữ liệu thêm" (file CSV/XLSX do người dùng chọn). Thuật toán luôn chạy trực tiếp trên
  bảng dữ liệu đang chọn (tiền xử lý -> vector hóa -> phân cụm -> đánh giá), KHÔNG đọc
  vector / nhãn cụm có sẵn của dữ liệu mẫu.
* Bảng dữ liệu chuẩn: listing_id | product_name | content (bài đăng/comment) | category_name | split
* split: mặc định "train"; một số bài được chọn NGẪU NHIÊN làm "test" (có category_name để kiểm tra đúng/sai).
* 4 trang cố định + trang Dashboard động:
    1. Danh mục sản phẩm          2. Dashboard phân tích dữ liệu
    3. Phương pháp & đánh giá     4. Lịch sử
    +  "Dashboard <tên dữ liệu>" (nền xanh dương nhạt) – chỉ mở khi bấm dòng trong trang Lịch sử,
       bấm lại đúng dòng đó để tắt.
* Mỗi lần chạy thuật toán được ghi vào artifacts/history/<mã lần chạy>/ và không bao giờ bị sửa.

Chạy:  python app/app.py
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # tránh sập do trùng thư viện OpenMP (torch + sklearn) trên Windows
import faulthandler
import hashlib
import json
import queue
import shutil
import re
import sys
import threading
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

# ---------------------------------------------------------------------------
# Hằng số
# ---------------------------------------------------------------------------
HISTORY_DIR = config.ARTIFACT_DIR / "history"
USER_VEC_DIR = config.ARTIFACT_DIR / "user_vectors"   # file vector người dùng thêm cho từng dữ liệu / phương pháp
ERROR_LOG = HISTORY_DIR / "_error.log"                # ghi lỗi chi tiết để dễ chẩn đoán
MAX_MATRIX_GB = 1.5                                   # ngưỡng ma trận khoảng cách đầy đủ (Agglomerative / K-Medoids)
UI_STATE = HISTORY_DIR / "_ui_state.json"          # chỉ lưu danh sách tab Dashboard đang mở
SAMPLE_CSV = config.CLEAN_CSV
SAMPLE_PHOBERT = config.VECTOR_DIR / "X_phobert.npy"   # chỉ dùng làm cache nếu máy không có PhoBERT
SAMPLE_PHOBERT_MAP = config.VECTOR_DIR / "phobert_mapping.csv"

VEC_NAMES = {"tfidf": "TF-IDF", "word2vec": "Word2Vec", "phobert": "PhoBERT"}
ALGO_NAMES = {"kmeans": "K-Means", "agglomerative": "Agglomerative", "kmedoids": "K-Medoids"}
COLS = ["listing_id", "product_name", "content", "category_name", "split"]
ROLE_TITLES = {"listing_id": "Mã bài (listing_id) – có thể bỏ trống", "product_name": "Tên sản phẩm / tiêu đề",
               "content": "Nội dung bài đăng / comment", "category_name": "Danh mục (category_name) – có thể bỏ trống"}
ALIASES = {
    "listing_id": ["listing_id", "id", "ma", "ma_bai", "stt", "comment_id", "post_id"],
    "product_name": ["product_name", "title", "tieu_de", "ten_san_pham", "name", "ten", "subject"],
    "content": ["content", "description", "comment", "noi_dung", "mo_ta", "text", "binh_luan", "review", "body"],
    "category_name": ["category_name", "category_group", "category", "danh_muc", "ten_danh_muc", "nhan", "label"],
}
TEST_FRAC = 0.15
MAX_ROWS = 1500
BLUE_BG = "#EAF4FF"        # nền trang Dashboard lần chạy
BLUE_TAB = "#CFE6FA"       # tab Dashboard (chưa chọn)
BLUE_TAB_SEL = "#9CCBF2"   # tab Dashboard (đang chọn)
FONT = "Segoe UI"
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D", "#BAB0AC", "#EECA3B"]


def short(text, n=220):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n].rstrip() + "…"


def fmt(v, nd=3):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


# ---------------------------------------------------------------------------
# Dữ liệu: đọc file, ánh xạ cột, chia train/test
# ---------------------------------------------------------------------------
class DataSet:
    def __init__(self, name, source, df):
        self.name, self.source, self.df = name, source, df.reset_index(drop=True)

    @property
    def key(self):
        raw = "|".join(self.df["listing_id"].astype(str).head(2000)) + str(len(self.df)) + self.name
        return hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]

    @property
    def source_label(self):
        return "Dữ liệu mẫu" if self.source == "sample" else "Dữ liệu thêm"


def read_table(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, dtype=str)
    last = None
    for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc, sep=None, engine="python")
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise last


def _norm_col(c):
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


def guess_mapping(raw):
    norm = {_norm_col(c): c for c in raw.columns}
    mapping = {}
    for role, names in ALIASES.items():
        mapping[role] = next((norm[n] for n in names if n in norm), "")
    return mapping


def build_dataset(raw, mapping, name, source):
    """Chuẩn hóa bảng người dùng thành 5 cột chuẩn (split = train cho tất cả)."""
    n = len(raw)
    pick = lambda role: raw[mapping[role]].fillna("").astype(str).str.strip() if mapping.get(role) else pd.Series([""] * n)
    out = pd.DataFrame({
        "listing_id": pick("listing_id"), "product_name": pick("product_name"),
        "content": pick("content"), "category_name": pick("category_name"),
    })
    if not out["product_name"].str.len().any():
        out["product_name"] = out["content"].str.slice(0, 80)
    if not out["content"].str.len().any():
        out["content"] = out["product_name"]
    out = out[(out["product_name"].str.len() > 0) | (out["content"].str.len() > 0)].reset_index(drop=True)
    ids = out["listing_id"].to_numpy(dtype=object).copy()
    bad = ((out["listing_id"] == "") | out["listing_id"].duplicated(keep="first")).to_numpy()
    for i in np.flatnonzero(bad):
        ids[i] = f"r{i + 1:06d}"
    out["listing_id"] = ids.astype(str)
    out["split"] = "train"
    return DataSet(name, source, out)


def load_sample():
    if not SAMPLE_CSV.exists():
        return None
    raw = pd.read_csv(SAMPLE_CSV, encoding="utf-8-sig", dtype=str)
    ds = build_dataset(raw, {"listing_id": "listing_id", "product_name": "product_name", "content": "description",
                             "category_name": "category_group"}, "Dữ liệu mẫu (Chợ Tốt)", "sample")
    return ds


def assign_test(df, n_test, seed=None):
    """Chọn ngẫu nhiên n_test bài làm test; còn lại là train."""
    df = df.copy()
    df["split"] = "train"
    n_test = int(max(0, min(n_test, len(df) - 2)))
    if n_test:
        rng = np.random.default_rng(seed)
        df.loc[df.index[rng.choice(len(df), n_test, replace=False)], "split"] = "test"
    return df


def default_test_count(n):
    return int(round(n * TEST_FRAC))


# ---------------------------------------------------------------------------
# Tiền xử lý + vector hóa (chạy trực tiếp trên dữ liệu đang chọn)
# ---------------------------------------------------------------------------
def tokenize_all(df):
    from src.text.cleaning import build_text
    from src.text.tokenization import tokenize
    return [tokenize(build_text(n, c)) for n, c in zip(df["product_name"], df["content"])]


def phobert_cached():
    return SAMPLE_PHOBERT.exists() and SAMPLE_PHOBERT_MAP.exists()


def phobert_available():
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


LIB_HINT = {"word2vec": "gensim", "phobert": "sentence-transformers"}


class RunCancelled(BaseException):
    """Người dùng bấm Dừng (BaseException để các khối 'except Exception' không nuốt mất)."""


def cleanup_temp(final=False):
    """Xóa dữ liệu tạm (file vector đã thêm, trạng thái tab; khi thoát còn xóa cả file log).
    KHÔNG đụng tới: Lịch sử (artifacts/history/<mã lần chạy>) và dữ liệu mẫu."""
    shutil.rmtree(USER_VEC_DIR, ignore_errors=True)
    names = ["_ui_state.json"] + (["_error.log", "_crash_trace.log"] if final else [])
    for n in names:
        try:
            (HISTORY_DIR / n).unlink()
        except OSError:
            pass


def user_vector_files(ds, method):
    return sorted(USER_VEC_DIR.glob(f"{ds.key}_{method}.*")) if USER_VEC_DIR.exists() else []


def load_vector_file(path, df):
    """Đọc file vector do người dùng thêm (.npy / .npz / .csv) và kiểm tra khớp số dòng với dữ liệu."""
    path = Path(path)
    ext, n = path.suffix.lower(), len(df)
    sparse_ok = False
    if ext == ".npy":
        X = np.load(path, allow_pickle=False)
    elif ext == ".npz":
        try:
            from scipy import sparse
            X = sparse.load_npz(path).tocsr()
            sparse_ok = True
        except Exception:  # noqa: BLE001
            z = np.load(path, allow_pickle=False)
            X = z[z.files[0]]
    elif ext in (".csv", ".txt"):
        t = pd.read_csv(path, encoding="utf-8-sig", dtype={"listing_id": str})
        if "listing_id" in t.columns:
            t = t.set_index("listing_id")
            missing = set(df["listing_id"]) - set(t.index)
            if missing:
                raise ValueError(f"File CSV thiếu vector của {len(missing):,} bài (đối chiếu theo cột listing_id).")
            t = t.loc[df["listing_id"]]
        X = t.select_dtypes("number").to_numpy(dtype=np.float32)
    else:
        raise ValueError("Chỉ hỗ trợ file .npy, .npz hoặc .csv.")
    if getattr(X, "ndim", 0) != 2:
        raise ValueError("File phải là ma trận 2 chiều (số bài × số chiều).")
    if X.shape[0] != n:
        raise ValueError(f"File có {X.shape[0]:,} dòng nhưng dữ liệu đang chọn có {n:,} dòng. Các dòng phải cùng thứ tự với bảng "
                         "dữ liệu, hoặc dùng file CSV có cột listing_id.")
    return X if sparse_ok else np.nan_to_num(np.asarray(X, dtype=np.float32))


def cached_sample_vectors(method, ds):
    """File vector có sẵn trong artifacts/ – chỉ áp dụng cho dữ liệu mẫu (đối chiếu theo listing_id)."""
    files = {"word2vec": (config.VECTOR_DIR / "X_word2vec.npy", config.VECTOR_DIR / "word2vec_mapping.csv"),
             "phobert": (SAMPLE_PHOBERT, SAMPLE_PHOBERT_MAP)}
    if ds.source != "sample" or method not in files:
        return None
    xp, mp = files[method]
    if not (xp.exists() and mp.exists()):
        return None
    mapping = pd.read_csv(mp, encoding="utf-8-sig", dtype={"listing_id": str})
    arr = np.load(xp)
    pos = dict(zip(mapping["listing_id"], mapping["row_index"]))
    if len(mapping) != len(arr) or not all(i in pos for i in ds.df["listing_id"]):
        return None
    return arr[[pos[i] for i in ds.df["listing_id"]]]


def compute_vectors(method, ds, tokens, train_mask, log, check=None):
    df = ds.df
    if method == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        docs = [" ".join(t) for t in tokens]
        big = int(train_mask.sum()) >= 30
        vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                              min_df=2 if big else 1, max_df=0.8 if big else 1.0, max_features=20000, sublinear_tf=True)
        vec.fit([d for d, m in zip(docs, train_mask) if m])
        return vec.transform(docs)
    if method == "word2vec":
        from src.vectorization.word2vec import document_vector, train_word2vec
        model = train_word2vec([t for t, m in zip(tokens, train_mask) if m])
        return np.vstack([document_vector(t, model)[0] for t in tokens])
    if method == "phobert":
        from src.text.cleaning import build_text
        from src.vectorization.phobert_encoder import EncoderConfig, PhoBERTEncoder
        enc = PhoBERTEncoder(EncoderConfig(show_progress_bar=False))
        texts = [build_text(n, c) for n, c in zip(df["product_name"], df["content"])]
        log("PhoBERT: đang tải mô hình (lần đầu cần Internet, vài trăm MB) – có thể mất vài phút…")
        enc._load_model()
        parts, step = [], 128
        for i in range(0, len(texts), step):
            if check:
                check()
            parts.append(enc.encode_texts(texts[i:i + step])[0])
            log(f"  PhoBERT đã mã hóa {min(i + step, len(texts)):,}/{len(texts):,} bài")
        return np.vstack(parts)
    raise ValueError(method)


def vectorize(method, ds, tokens, train_mask, log, check=None):
    """Thứ tự: (1) file vector người dùng đã thêm -> (2) tự tính -> (3) file có sẵn trong artifacts (dữ liệu mẫu) -> (4) báo cần thêm file."""
    name = VEC_NAMES[method]
    files = user_vector_files(ds, method)
    if files:
        log(f"{name}: dùng file vector bạn đã thêm ({files[0].name}).")
        return load_vector_file(files[0], ds.df)
    if method == "phobert":   # mã hóa PhoBERT thật rất chậm nên dữ liệu mẫu dùng file có sẵn trước
        X = cached_sample_vectors(method, ds)
        if X is not None:
            log("PhoBERT: dùng vector PhoBERT đã mã hóa sẵn của dữ liệu mẫu (không cần tải mô hình).")
            return X
    try:
        return compute_vectors(method, ds, tokens, train_mask, log, check)
    except (ImportError, OSError) as exc:   # thiếu thư viện / không tải được mô hình
        X = cached_sample_vectors(method, ds)
        if X is not None:
            log(f"{name}: không tự tính được ({type(exc).__name__}) – dùng file vector có sẵn trong artifacts/vectors/.")
            return X
        raise FileNotFoundError(
            f"Không tính được {name} ({type(exc).__name__}: {exc}) và không tìm thấy file vector có sẵn. "
            f"→ Bấm 'Thêm file…' cạnh {name} để thêm file vector (.npy/.npz/.csv), hoặc cài: pip install {LIB_HINT.get(method, '')}") from exc


def _rows(X, mask):
    return X[np.flatnonzero(mask)]


def check_size(algo, n_train):
    if algo in ("agglomerative", "kmedoids"):
        gb = n_train * n_train * 8 / 1024 ** 3
        if gb > MAX_MATRIX_GB:
            raise MemoryError(f"{ALGO_NAMES[algo]} cần ma trận khoảng cách ~{gb:.1f} GB cho {n_train:,} bài train "
                              f"(giới hạn {MAX_MATRIX_GB} GB). Hãy dùng K-Means hoặc giảm số bài.")


def cluster_train(algo, X, k, seed):
    check_size(algo, X.shape[0])
    if algo == "kmeans":
        from src.clustering.kmeans import fit_predict
        return np.asarray(fit_predict(X, k, seed))
    if algo == "agglomerative":
        from src.clustering.agglomerative import fit_predict
        return np.asarray(fit_predict(X, k))
    if algo == "kmedoids":
        from src.clustering.kmedoids import KMedoids
        return np.asarray(KMedoids(n_clusters=k, metric="cosine", max_iter=100, random_state=seed).fit_predict(X))
    raise ValueError(algo)


def assign_by_centroid(Xtr, labels, Xte):
    """Gán bài test vào cụm có tâm (trung bình vector đã chuẩn hóa) gần nhất theo cosine."""
    from sklearn.preprocessing import normalize
    A, B = normalize(Xtr), normalize(Xte)
    ids = np.unique(labels)
    cents = np.vstack([np.asarray(A[np.flatnonzero(labels == c)].mean(axis=0)).ravel() for c in ids])
    cents = cents / np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
    sims = np.asarray(B @ cents.T)
    return ids[np.argmax(sims, axis=1)]


def category_eval(train_cats, labels, test_cats, test_pred):
    """Purity / ARI / NMI (train) và độ chính xác gán danh mục (test) – chỉ khi có category_name."""
    out = dict(purity=np.nan, ari=np.nan, nmi=np.nan, test_accuracy=np.nan, n_test_labeled=0)
    tc = pd.Series(train_cats).astype(str).to_numpy()
    known = tc != ""
    if known.sum() < 2 or len(set(tc[known])) < 2:
        return out, {}
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    lab, cat = np.asarray(labels)[known], tc[known]
    mapping = {}
    hit = 0
    for c in np.unique(lab):
        vc = pd.Series(cat[lab == c]).value_counts()
        mapping[int(c)] = vc.index[0]
        hit += vc.iloc[0]
    out["purity"] = hit / len(lab)
    out["ari"] = float(adjusted_rand_score(cat, lab))
    out["nmi"] = float(normalized_mutual_info_score(cat, lab))
    te = pd.Series(test_cats).astype(str).to_numpy()
    ok = te != ""
    if ok.sum():
        pred_cat = np.array([mapping.get(int(c), "") for c in np.asarray(test_pred)[ok]])
        out["test_accuracy"] = float(np.mean(pred_cat == te[ok]))
        out["n_test_labeled"] = int(ok.sum())
    return out, mapping


def cluster_keywords(tokens, labels, top_n=8):
    """c-TF-IDF đơn giản: từ nổi bật của từng cụm so với toàn bộ."""
    per = {}
    total = Counter()
    for toks, c in zip(tokens, labels):
        cnt = per.setdefault(int(c), Counter())
        cnt.update(toks)
        total.update(toks)
    avg = sum(sum(c.values()) for c in per.values()) / max(len(per), 1)
    rows = []
    for c, cnt in per.items():
        size = sum(cnt.values()) or 1
        scored = sorted(((w, f / size * np.log(1 + avg / total[w])) for w, f in cnt.items() if f >= 2 or size < 200),
                        key=lambda x: -x[1])[:top_n]
        rows += [(c, w.replace("_", " "), s) for w, s in scored]
    return pd.DataFrame(rows, columns=["cluster_id", "keyword", "weight"])


# ---------------------------------------------------------------------------
# Chạy một lần (nhiều cấu hình) và ghi vào Lịch sử
# ---------------------------------------------------------------------------
def run_session(ds, vecs, algos, ks, seed, log, progress, cancel=None):
    """Chạy tất cả tổ hợp vector hóa x thuật toán x k trên ds, lưu vào artifacts/history/. Trả về session_id."""
    from src.evaluation.clustering_metrics import compute_clustering_metrics

    def stop_check():
        if cancel is not None and cancel.is_set():
            raise RunCancelled()
    df = ds.df.copy()
    train_mask = (df["split"] == "train").to_numpy()
    test_mask = ~train_mask
    if train_mask.sum() < 10:
        raise ValueError("Cần ít nhất 10 bài train để phân cụm.")
    log(f"Dữ liệu: {ds.name} – {len(df):,} bài (train {train_mask.sum():,} / test {test_mask.sum():,}).")
    stop_check()
    log("Tiền xử lý + tách từ tiếng Việt…")
    tokens = tokenize_all(df)
    stop_check()
    total = len(vecs) * len(algos) * len(ks)
    done = 0
    metrics, labels_rows, kw_frames = [], [], []
    tr_cats = df.loc[train_mask, "category_name"].to_numpy()
    te_cats = df.loc[test_mask, "category_name"].to_numpy()
    ids_all = df["listing_id"].to_numpy()
    tr_tokens = [t for t, m in zip(tokens, train_mask) if m]
    for vec in vecs:
        stop_check()
        log(f"Vector hóa: {VEC_NAMES[vec]}…")
        try:
            X = vectorize(vec, ds, tokens, train_mask, log, stop_check)
            Xtr, Xte = _rows(X, train_mask), _rows(X, test_mask)
            err_vec = ""
        except Exception as exc:  # noqa: BLE001
            err_vec = f"{type(exc).__name__}: {exc}".replace("\n", " ")
            if isinstance(exc, ImportError):
                pkg = {"gensim": "gensim", "sentence_transformers": "sentence-transformers"}.get(getattr(exc, "name", ""), getattr(exc, "name", ""))
                err_vec += f"  → Cài bằng: pip install {pkg}"
            write_error_log(f"vectorize {vec}\n{traceback.format_exc()}")
            log(f"  ✗ {VEC_NAMES[vec]} lỗi: {err_vec}")
        for algo in algos:
            for k in ks:
                stop_check()
                done += 1
                key = f"{vec}_{algo}_k{k}"
                row = dict(config_key=key, vectorization=vec, algorithm=algo, k=k, seed=seed, n_train=int(train_mask.sum()),
                           n_test=int(test_mask.sum()), status="ok", error="")
                if err_vec:
                    row.update(status="error", error=err_vec)
                    metrics.append(row)
                    progress(done, total)
                    continue
                t0 = time.perf_counter()
                try:
                    lab = cluster_train(algo, Xtr, k, seed)
                    m = compute_clustering_metrics(Xtr, lab, ids_all[train_mask])
                    pred = assign_by_centroid(Xtr, lab, Xte) if test_mask.any() else np.array([], dtype=int)
                    ev, _ = category_eval(tr_cats, lab, te_cats, pred)
                    row.update({k2: m.get(k2) for k2 in ("n_clusters", "compactness_cosine", "separation_cosine",
                                                         "silhouette_cosine", "negative_silhouette_rate",
                                                         "min_cluster_size", "max_cluster_size")})
                    row.update(ev)
                    row["elapsed_seconds"] = time.perf_counter() - t0
                    for i, c in zip(ids_all[train_mask], lab):
                        labels_rows.append((key, i, "train", int(c)))
                    for i, c in zip(ids_all[test_mask], pred):
                        labels_rows.append((key, i, "test", int(c)))
                    kw = cluster_keywords(tr_tokens, lab)
                    kw.insert(0, "config_key", key)
                    kw_frames.append(kw)
                    log(f"  ✓ {VEC_NAMES[vec]} · {ALGO_NAMES[algo]} · k={k}: silhouette {fmt(row['silhouette_cosine'])}"
                        f"{'' if np.isnan(ev['test_accuracy']) else f', đúng test {ev['test_accuracy']:.0%}'}")
                except Exception as exc:  # noqa: BLE001
                    write_error_log(f"{key}\n{traceback.format_exc()}")
                    row.update(status="error", error=f"{type(exc).__name__}: {exc}".replace("\n", " "), elapsed_seconds=time.perf_counter() - t0)
                    log(f"  ✗ {VEC_NAMES[vec]} · {ALGO_NAMES[algo]} · k={k}: {row['error']}")
                metrics.append(row)
                progress(done, total)
    stop_check()
    mdf = pd.DataFrame(metrics)
    ok = mdf[mdf["status"] == "ok"]
    if ok.empty:
        raise RuntimeError("Không cấu hình nào chạy thành công. Xem nhật ký phía trên.")
    best = ok.sort_values(["silhouette_cosine", "k"], ascending=[False, True]).iloc[0]
    now = datetime.now()
    sid = f"{now:%Y%m%d_%H%M%S}_{ds.key}"
    folder = HISTORY_DIR / sid
    folder.mkdir(parents=True, exist_ok=False)
    df.to_csv(folder / "dataset.csv", index=False, encoding="utf-8-sig")
    mdf.to_csv(folder / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(labels_rows, columns=["config_key", "listing_id", "split", "cluster_id"]).to_csv(
        folder / "labels.csv", index=False, encoding="utf-8-sig")
    pd.concat(kw_frames).to_csv(folder / "keywords.csv", index=False, encoding="utf-8-sig")
    meta = dict(session_id=sid, created_at=now.strftime("%Y-%m-%d %H:%M:%S"), dataset_name=ds.name, source=ds.source,
                n_rows=int(len(df)), n_train=int(train_mask.sum()), n_test=int(test_mask.sum()),
                n_categories=int(df.loc[df["category_name"] != "", "category_name"].nunique()),
                vectorizations=list(vecs), algorithms=list(algos), k_values=list(ks), seed=int(seed),
                n_configs=int(len(mdf)), n_ok=int(len(ok)), best_config=str(best["config_key"]),
                best_label=f"{VEC_NAMES[best['vectorization']]} · {ALGO_NAMES[best['algorithm']]} · k={int(best['k'])}",
                best_silhouette=float(best["silhouette_cosine"]),
                best_test_accuracy=None if pd.isna(best.get("test_accuracy")) else float(best["test_accuracy"]))
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")  # ghi cuối cùng
    log(f"Đã lưu vào Lịch sử: {sid}")
    return sid


def write_error_log(text):
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        with open(ERROR_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")
    except OSError:
        pass


def list_sessions():
    rows = []
    if HISTORY_DIR.exists():
        for p in HISTORY_DIR.glob("*/meta.json"):
            try:
                rows.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001
                continue
    return sorted(rows, key=lambda m: m["created_at"], reverse=True)


def read_hist(sid, name):
    p = HISTORY_DIR / sid / name
    return pd.read_csv(p, encoding="utf-8-sig", dtype={"listing_id": str, "category_name": str}, keep_default_na=False) \
        if name in ("dataset.csv",) else pd.read_csv(p, encoding="utf-8-sig", dtype={"listing_id": str})


# ---------------------------------------------------------------------------
# Thành phần giao diện dùng chung
# ---------------------------------------------------------------------------
def make_table(parent, columns, widths=None, height=10):
    frame = ttk.Frame(parent)
    tree = ttk.Treeview(frame, columns=columns, show="headings", height=height, selectmode="browse")
    ysb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    xsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
    for i, col in enumerate(columns):
        tree.heading(col, text=col)
        tree.column(col, width=(widths[i] if widths else 120), anchor="w", stretch=False)
    tree.grid(row=0, column=0, sticky="nsew")
    ysb.grid(row=0, column=1, sticky="ns")
    xsb.grid(row=1, column=0, sticky="ew")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    tree.container = frame
    return tree


def fill_table(tree, rows, iids=None):
    tree.delete(*tree.get_children())
    for n, row in enumerate(rows):
        vals = [("" if (not isinstance(v, (list, tuple)) and pd.isna(v)) else v) for v in row]
        tree.insert("", "end", iid=(iids[n] if iids else None), values=vals)


def draw_bars(canvas, labels, values, color="#4C78A8"):
    canvas.delete("all")
    if not len(values):
        return
    canvas.update_idletasks()
    width = max(canvas.winfo_width(), 300)
    top, row_h, label_w = 8, 24, 190
    biggest = max(values) or 1
    canvas.configure(scrollregion=(0, 0, width, top + row_h * len(values) + 8))
    for i, (label, value) in enumerate(zip(labels, values)):
        y = top + i * row_h
        canvas.create_text(label_w - 6, y + row_h / 2, text=short(label, 28), anchor="e", font=(FONT, 9))
        bar_w = (width - label_w - 70) * value / biggest
        canvas.create_rectangle(label_w, y + 3, label_w + bar_w, y + row_h - 3, fill=color, outline="")
        canvas.create_text(label_w + bar_w + 6, y + row_h / 2, text=f"{value:,}", anchor="w", font=(FONT, 9))


def metric(parent, title, style_suffix=""):
    box = ttk.LabelFrame(parent, text=title, padding=(14, 6), style=f"{style_suffix}TLabelframe" if style_suffix else "TLabelframe")
    value = ttk.Label(box, text="-", font=(FONT, 15, "bold"), style=f"{style_suffix}TLabel" if style_suffix else "TLabel")
    value.pack()
    box.value = value
    return box


class ScrollFrame(ttk.Frame):
    """Khung cuộn dọc + ngang; đặt nội dung vào self.body."""

    def __init__(self, parent, style=None):
        super().__init__(parent, style=style) if style else super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, bg=BLUE_BG if style == "Blue.TFrame" else None)
        ys = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        xs = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.body = ttk.Frame(self.canvas, style=style) if style else ttk.Frame(self.canvas)
        self._win = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=max(e.width, 1100)))
        for w in (self.canvas, self.body):
            w.bind("<Enter>", self._bind_wheel)
            w.bind("<Leave>", self._unbind_wheel)

    def _bind_wheel(self, _e):
        self.canvas.bind_all("<MouseWheel>", lambda ev: self.canvas.yview_scroll(int(-ev.delta / 120), "units"))
        self.canvas.bind_all("<Shift-MouseWheel>", lambda ev: self.canvas.xview_scroll(int(-ev.delta / 120), "units"))

    def _unbind_wheel(self, _e):
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Shift-MouseWheel>")


class MplPanel(ttk.Frame):
    """Khung biểu đồ matplotlib. draw(fn): fn(ax) vẽ lên trục; add_tip(patch, text) để hiện chú thích khi rê chuột."""

    def __init__(self, parent, figsize=(5.4, 3.2), toolbar=False, style=None):
        super().__init__(parent, style=style) if style else super().__init__(parent)
        self.fig = Figure(figsize=figsize, dpi=90, facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        if toolbar:
            tb = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
            tb.update()
            tb.pack(fill="x")
        self.tip_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.tip_var, foreground="#444444", style=("Blue.TLabel" if style else "TLabel")).pack(anchor="w")
        self.tips = []
        self.canvas.mpl_connect("motion_notify_event", self._hover)

    def add_tip(self, patch, text):
        self.tips.append((patch, text))

    def _hover(self, event):
        if event.inaxes is None:
            return
        for patch, text in self.tips:
            if patch.contains(event)[0]:
                self.tip_var.set(text)
                return
        self.tip_var.set("")

    def draw(self, fn, message=None):
        self.fig.clear()
        self.tips = []
        self.tip_var.set("")
        ax = self.fig.add_subplot(111)
        if message:
            ax.axis("off")
            ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=10, color="#777777", wrap=True)
        else:
            try:
                fn(ax, self)
            except Exception as exc:  # noqa: BLE001
                ax.clear()
                ax.axis("off")
                msg = str(exc) if isinstance(exc, ValueError) else f"Không vẽ được biểu đồ:\n{type(exc).__name__}: {exc}"
                ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=9, color="#777777", wrap=True)
        self.fig.tight_layout()
        self.canvas.draw_idle()


class TabHost(ttk.Frame):
    """Thanh tab tự vẽ (để mỗi tab có màu riêng, thêm/bớt tab động, tab xanh có nút ✕)."""

    def __init__(self, parent):
        super().__init__(parent)
        self.bar = tk.Frame(self, bg="#D9D9D9")
        self.bar.pack(fill="x")
        self.area = ttk.Frame(self)
        self.area.pack(fill="both", expand=True)
        self.tabs = {}      # key -> dict(btn, parts, factory, frame, color, sel)
        self.order = []
        self.current = None
        self.on_select = None
        self.on_close = None

    def add(self, key, title, frame_factory, color="#E8E8E8", sel_color="#FFFFFF", closable=False):
        btn = tk.Frame(self.bar, bg=color, bd=1, relief="solid", cursor="hand2")
        lbl = tk.Label(btn, text=title, bg=color, padx=14, pady=6, font=(FONT, 10), cursor="hand2")
        lbl.pack(side="left")
        parts = [lbl]
        if closable:
            x = tk.Label(btn, text="✕", bg=color, fg="#444444", padx=7, font=(FONT, 10, "bold"), cursor="hand2")
            x.pack(side="left", padx=(0, 4))
            x.bind("<Button-1>", lambda e, k=key: self.close(k))
            x.bind("<Enter>", lambda e, w=x: w.configure(fg="#D32F2F"))
            x.bind("<Leave>", lambda e, w=x: w.configure(fg="#444444"))
            parts.append(x)
        for w in (btn, lbl):
            w.bind("<Button-1>", lambda e, k=key: self.select(k))
        self.tabs[key] = dict(btn=btn, parts=parts, factory=frame_factory, frame=None, color=color, sel=sel_color)
        self.order.append(key)
        btn.pack(side="left", padx=(2, 0), pady=(3, 0))

    def _paint(self, key, selected):
        t = self.tabs[key]
        color = t["sel"] if selected else t["color"]
        t["btn"].configure(bg=color)
        for w in t["parts"]:
            w.configure(bg=color)
        t["parts"][0].configure(font=(FONT, 10, "bold" if selected else "normal"))

    def select(self, key):
        if key not in self.tabs:
            return
        if self.current and self.current in self.tabs:
            old = self.tabs[self.current]
            self._paint(self.current, False)
            if old["frame"] is not None:
                old["frame"].pack_forget()
        tab = self.tabs[key]
        if tab["frame"] is None:
            tab["frame"] = tab["factory"](self.area)
        tab["frame"].pack(fill="both", expand=True)
        self._paint(key, True)
        self.current = key
        if self.on_select:
            self.on_select(key)

    def close(self, key):
        self.remove(key)
        if self.on_close:
            self.on_close(key)

    def remove(self, key):
        if key not in self.tabs:
            return
        was = self.current == key
        tab = self.tabs.pop(key)
        tab["btn"].destroy()
        if tab["frame"] is not None:
            tab["frame"].destroy()
        self.order.remove(key)
        if was:
            self.current = None
            self.select("history" if "history" in self.tabs else self.order[0])


# ---------------------------------------------------------------------------
# Biểu đồ đánh giá (cố định, chỉ đổi dữ liệu)
# ---------------------------------------------------------------------------
def _name(v, a):
    return f"{VEC_NAMES.get(v, v)} · {ALGO_NAMES.get(a, a)}"


def _ok(m):
    return m[m["status"] == "ok"].copy() if len(m) else m


def _best_per_method(m):
    ok = _ok(m)
    if ok.empty:
        return ok
    ok = ok.sort_values(["silhouette_cosine", "k"], ascending=[False, True])
    return ok.groupby(["vectorization", "algorithm"], sort=False).head(1)


def ch_silhouette_k(ax, pan, m):
    ok = _ok(m)
    for i, ((v, a), g) in enumerate(ok.groupby(["vectorization", "algorithm"])):
        g = g.sort_values("k")
        ax.plot(g["k"], g["silhouette_cosine"], marker="o", label=_name(v, a), color=PALETTE[i % 10])
    ax.set_xlabel("Số cụm k")
    ax.set_ylabel("Silhouette (cosine)")
    ax.set_title("Silhouette theo k")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def ch_comp_sep(ax, pan, m):
    ok = _ok(m)
    for i, ((v, a), g) in enumerate(ok.groupby(["vectorization", "algorithm"])):
        sc = ax.scatter(g["compactness_cosine"], g["separation_cosine"], s=30 + 6 * g["k"], alpha=0.75, color=PALETTE[i % 10], label=_name(v, a))
        pan.add_tip(sc, f"{_name(v, a)}")
    ax.set_xlabel("Compactness (thấp = chặt)")
    ax.set_ylabel("Separation (cao = tách xa)")
    ax.set_title("Compactness vs Separation")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def _bar(ax, pan, labels, vals, title, ylabel, fmtv="{:.3f}"):
    bars = ax.bar(range(len(vals)), vals, color=[PALETTE[i % 10] for i in range(len(vals))])
    for b, lab, v in zip(bars, labels, vals):
        pan.add_tip(b, f"{lab}: {fmtv.format(v) if pd.notna(v) else '-'}")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=7, rotation=35, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)


def ch_best_bar(ax, pan, m):
    b = _best_per_method(m)
    _bar(ax, pan, [_name(v, a) + f" (k={int(k)})" for v, a, k in zip(b["vectorization"], b["algorithm"], b["k"])],
         list(b["silhouette_cosine"]), "Silhouette tốt nhất của mỗi phương pháp", "Silhouette")


def ch_test_acc(ax, pan, m):
    b = _best_per_method(m)
    vals = [np.nan if pd.isna(x) else x for x in b["test_accuracy"]]
    if all(pd.isna(vals)):
        raise ValueError("Dữ liệu chưa có category_name nên không kiểm tra đúng/sai test được")
    _bar(ax, pan, [_name(v, a) for v, a in zip(b["vectorization"], b["algorithm"])], [0 if pd.isna(x) else x for x in vals],
         "Độ đúng trên tập test (cấu hình tốt nhất)", "Tỷ lệ đúng", "{:.1%}")
    ax.set_ylim(0, 1)


def ch_time(ax, pan, m):
    ok = _ok(m)
    g = ok.groupby(["vectorization", "algorithm"])["elapsed_seconds"].mean().reset_index()
    _bar(ax, pan, [_name(v, a) for v, a in zip(g["vectorization"], g["algorithm"])], list(g["elapsed_seconds"]),
         "Thời gian phân cụm trung bình", "Giây", "{:.2f}s")


def ch_heat(ax, pan, m):
    ok = _ok(m)
    piv = ok.groupby(["vectorization", "algorithm"])["silhouette_cosine"].max().unstack()
    piv = piv.reindex(index=[v for v in VEC_NAMES if v in piv.index], columns=[a for a in ALGO_NAMES if a in piv.columns])
    arr = piv.to_numpy(dtype=float)
    top = np.nanmax(arr) if np.isfinite(arr).any() else 1
    ax.imshow(arr, cmap="Blues", aspect="auto", vmin=0, vmax=max(top * 1.25, 1e-9))
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([ALGO_NAMES[a] for a in piv.columns], fontsize=8)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([VEC_NAMES[v] for v in piv.index], fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 * top else "black")
    ax.set_title("Silhouette tốt nhất: vector hóa × thuật toán")


def ch_purity_k(ax, pan, m):
    ok = _ok(m)
    if ok["purity"].isna().all():
        raise ValueError("Dữ liệu chưa có category_name nên chưa tính được Purity")
    for i, ((v, a), g) in enumerate(ok.groupby(["vectorization", "algorithm"])):
        g = g.sort_values("k")
        ax.plot(g["k"], g["purity"], marker="s", label=_name(v, a), color=PALETTE[i % 10])
    ax.set_xlabel("Số cụm k")
    ax.set_ylabel("Purity (so với category_name)")
    ax.set_title("Purity theo k")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


EVAL_CHARTS = [ch_silhouette_k, ch_heat, ch_comp_sep, ch_best_bar, ch_test_acc, ch_time]


# ---------------------------------------------------------------------------
# Hộp thoại chọn cột cho "Dữ liệu thêm"
# ---------------------------------------------------------------------------
class MappingDialog(tk.Toplevel):
    def __init__(self, parent, columns, guess, filename):
        super().__init__(parent)
        self.title("Chọn cột dữ liệu")
        self.transient(parent)
        self.result = None
        self.vars = {}
        ttk.Label(self, text=f"File: {filename}\nChọn cột tương ứng (cần ít nhất Tên sản phẩm hoặc Nội dung):",
                  justify="left").grid(row=0, column=0, columnspan=2, padx=12, pady=(12, 6), sticky="w")
        for i, role in enumerate(ROLE_TITLES, start=1):
            ttk.Label(self, text=ROLE_TITLES[role]).grid(row=i, column=0, padx=12, pady=4, sticky="w")
            var = tk.StringVar(value=guess.get(role, ""))
            ttk.Combobox(self, textvariable=var, values=[""] + list(columns), state="readonly", width=34).grid(row=i, column=1, padx=12, pady=4)
            self.vars[role] = var
        bar = ttk.Frame(self)
        bar.grid(row=6, column=0, columnspan=2, pady=12)
        ttk.Button(bar, text="Dùng bộ cột này", command=self.ok).pack(side="left", padx=6)
        ttk.Button(bar, text="Hủy", command=self.destroy).pack(side="left", padx=6)
        self.grab_set()
        self.wait_window()

    def ok(self):
        res = {r: v.get() for r, v in self.vars.items()}
        if not (res["product_name"] or res["content"]):
            messagebox.showwarning("Thiếu cột", "Hãy chọn ít nhất cột Tên sản phẩm hoặc Nội dung.", parent=self)
            return
        self.result = res
        self.destroy()


# ---------------------------------------------------------------------------
# Trang 1: Danh mục sản phẩm
# ---------------------------------------------------------------------------
class OverviewView(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=8)
        self.app = app
        top = ttk.Frame(self)
        top.pack(fill="x")
        self.kpis = {}
        for title in ("Số bài đăng / comment", "Số danh mục", "Train", "Test"):
            m = metric(top, title)
            m.pack(side="left", padx=(0, 8))
            self.kpis[title] = m.value
        mid = ttk.Frame(self)
        mid.pack(fill="x", pady=8)
        self.cat_table = make_table(mid, ["category_name", "Số bài"], [260, 80], height=5)
        self.cat_table.container.pack(side="left", fill="y")
        chart = ttk.Frame(mid)
        chart.pack(side="left", fill="both", expand=True, padx=(10, 0))
        self.cat_canvas = tk.Canvas(chart, height=130, bg="white", highlightthickness=1, highlightbackground="#cccccc")
        self.cat_canvas.pack(fill="both", expand=True)
        self.cat_canvas.bind("<Configure>", lambda e: self.draw_cats())
        self.counts = pd.Series(dtype=int)

        filt = ttk.LabelFrame(self, text="Xem bài đăng / comment theo danh mục", padding=6)
        filt.pack(fill="both", expand=True)
        bar = ttk.Frame(filt)
        bar.pack(fill="x")
        ttk.Label(bar, text="category_name:").pack(side="left")
        self.cat_var = tk.StringVar(value="Tất cả")
        self.cat_box = ttk.Combobox(bar, textvariable=self.cat_var, state="readonly", width=30)
        self.cat_box.pack(side="left", padx=6)
        self.cat_box.bind("<<ComboboxSelected>>", lambda e: self.refresh_products())
        ttk.Label(bar, text="Từ khóa (tên / nội dung):").pack(side="left", padx=(12, 0))
        self.kw_var = tk.StringVar()
        entry = ttk.Entry(bar, textvariable=self.kw_var, width=26)
        entry.pack(side="left", padx=6)
        entry.bind("<Return>", lambda e: self.refresh_products())
        ttk.Button(bar, text="Lọc", command=self.refresh_products).pack(side="left")
        self.count_label = ttk.Label(bar, text="")
        self.count_label.pack(side="right")

        body = ttk.PanedWindow(filt, orient="horizontal")
        body.pack(fill="both", expand=True, pady=(6, 0))
        self.prod_table = make_table(body, ["listing_id", "product_name", "content (bài đăng/comment)", "category_name", "split"],
                                     [100, 250, 330, 160, 55], height=9)
        body.add(self.prod_table.container, weight=3)
        self.prod_table.bind("<<TreeviewSelect>>", lambda e: self.show_detail(self.prod_table))

        right = ttk.Frame(body)
        body.add(right, weight=2)
        tbox = ttk.LabelFrame(right, text="Bài kiểm tra (split = test) – chọn ngẫu nhiên", padding=4)
        tbox.pack(fill="both", expand=True)
        ctl = ttk.Frame(tbox)
        ctl.pack(fill="x")
        ttk.Label(ctl, text="Số bài test:").pack(side="left")
        self.n_test = tk.IntVar(value=0)
        ttk.Spinbox(ctl, from_=0, to=100000, textvariable=self.n_test, width=7).pack(side="left", padx=4)
        ttk.Button(ctl, text="Chọn ngẫu nhiên", command=self.random_test).pack(side="left", padx=4)
        ttk.Button(ctl, text="Bỏ hết test", command=lambda: self.random_test(0)).pack(side="left")
        self.test_table = make_table(tbox, ["listing_id", "product_name", "category_name"], [90, 210, 130], height=4)
        self.test_table.container.pack(fill="both", expand=True, pady=(4, 0))
        self.test_table.bind("<<TreeviewSelect>>", lambda e: self.show_detail(self.test_table))
        ttk.Label(tbox, text="Train = bài có danh mục sẵn; Test = bài ngẫu nhiên để kiểm tra đúng/sai (xem Dashboard lần chạy).",
                  foreground="#555555", wraplength=420, justify="left").pack(anchor="w", pady=2)
        dbox = ttk.LabelFrame(right, text="Chi tiết bài đăng", padding=4)
        dbox.pack(fill="both", expand=True, pady=(6, 0))
        self.detail = tk.Text(dbox, wrap="word", width=40, height=5, font=(FONT, 10), state="disabled")
        dsb = ttk.Scrollbar(dbox, command=self.detail.yview)
        self.detail.configure(yscrollcommand=dsb.set)
        self.detail.pack(side="left", fill="both", expand=True)
        dsb.pack(side="right", fill="y")
        self.refresh(reset_test=False)

    def draw_cats(self):
        draw_bars(self.cat_canvas, list(self.counts.index), [int(v) for v in self.counts.values])

    def cats(self):
        return self.app.ds.df["category_name"].replace("", "(chưa có danh mục)")

    def refresh(self, reset_test=False):
        df = self.app.ds.df
        self.counts = self.cats().value_counts()
        c = df["split"].value_counts()
        real = df.loc[df["category_name"] != "", "category_name"].nunique()
        for title, val in (("Số bài đăng / comment", f"{len(df):,}"), ("Số danh mục", str(real)),
                           ("Train", f"{c.get('train', 0):,}"), ("Test", f"{c.get('test', 0):,}")):
            self.kpis[title].configure(text=val)
        fill_table(self.cat_table, [(k, v) for k, v in self.counts.items()])
        self.draw_cats()
        self.cat_box.configure(values=["Tất cả"] + list(self.counts.index))
        if self.cat_var.get() not in ["Tất cả"] + list(self.counts.index):
            self.cat_var.set("Tất cả")
        self.n_test.set(int(c.get("test", 0)))
        self.refresh_products()
        self.refresh_tests()

    def refresh_products(self):
        df = self.app.ds.df
        view = df
        if self.cat_var.get() != "Tất cả":
            view = view[self.cats() == self.cat_var.get()]
        kw = self.kw_var.get().strip()
        if kw:
            hit = view["product_name"].str.contains(kw, case=False, regex=False) | view["content"].str.contains(kw, case=False, regex=False)
            view = view[hit]
        shown = view.head(MAX_ROWS)
        fill_table(self.prod_table, [(r.listing_id, r.product_name, short(r.content, 150), r.category_name, r.split)
                                     for r in shown.itertuples(index=False)], iids=[str(i) for i in shown.index])
        extra = f" (hiện {MAX_ROWS:,} dòng đầu)" if len(view) > MAX_ROWS else ""
        self.count_label.configure(text=f"{len(view):,} bài{extra}")
        self.set_detail("")

    def refresh_tests(self):
        t = self.app.ds.df[self.app.ds.df["split"] == "test"]
        fill_table(self.test_table, [(r.listing_id, r.product_name, r.category_name) for r in t.itertuples(index=False)],
                   iids=[str(i) for i in t.index])

    def random_test(self, n=None):
        try:
            n = self.n_test.get() if n is None else n
        except tk.TclError:
            messagebox.showwarning("Số bài test", "Hãy nhập số nguyên.")
            return
        ds = self.app.ds
        ds.df = assign_test(ds.df, n, seed=None)
        self.refresh()
        self.app.after_split_change()

    def set_detail(self, text):
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")

    def show_detail(self, tree):
        sel = tree.selection()
        if not sel:
            return
        row = self.app.ds.df.loc[int(sel[0])]
        self.set_detail(f"{row['product_name']}\ncategory_name: {row['category_name'] or '(chưa có)'}   ·   split: {row['split']}\n\n{row['content']}")


# ---------------------------------------------------------------------------
# Trang 2: Dashboard phân tích dữ liệu (biểu đồ + pivot table, đổi theo dữ liệu đang chọn)
# ---------------------------------------------------------------------------
def _words(s):
    return s.str.split().str.len().fillna(0).astype(int)


def analysis_frame(df):
    an = pd.DataFrame({"category_name": df["category_name"].replace("", "(chưa có)"), "split": df["split"]})
    an["Số từ nội dung"] = _words(df["content"])
    an["Số từ tên"] = _words(df["product_name"])
    bins = [-1, 19, 49, 99, 199, 10 ** 9]
    labels = ["<20 từ", "20-49", "50-99", "100-199", "≥200"]
    an["nhóm độ dài nội dung"] = pd.cut(an["Số từ nội dung"], bins, labels=labels).astype(str)
    an["nhóm độ dài tên"] = pd.cut(an["Số từ tên"], [-1, 4, 7, 10, 10 ** 9], labels=["≤4 từ", "5-7", "8-10", ">10"]).astype(str)
    first = df["product_name"].str.lower().str.split().str[0].fillna("")
    top = first.value_counts().head(10).index
    an["từ đầu tên"] = first.where(first.isin(top), "khác")
    return an


def _stop():
    try:
        from src.text.tokenization import STOPWORDS
        return STOPWORDS
    except Exception:  # noqa: BLE001
        return set()


def a_category(ax, pan, df, an):
    c = an["category_name"].value_counts().head(15)[::-1]
    bars = ax.barh(range(len(c)), c.values, color=PALETTE[0])
    for b, k, v in zip(bars, c.index, c.values):
        pan.add_tip(b, f"{k}: {v:,} bài")
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels([short(k, 26) for k in c.index], fontsize=8)
    ax.set_title("Phân bố danh mục")
    ax.set_xlabel("Số bài")


def _hist(ax, s, title, xlabel):
    ax.hist(s, bins=30, color=PALETTE[0], edgecolor="white")
    ax.axvline(s.median(), color="#E45756", linestyle="--", label=f"Trung vị {s.median():.0f}")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Số bài")
    ax.legend()


def a_len_content(ax, pan, df, an):
    _hist(ax, an["Số từ nội dung"], "Phân bố độ dài nội dung", "Số từ")


def a_len_name(ax, pan, df, an):
    _hist(ax, an["Số từ tên"], "Phân bố độ dài tên sản phẩm", "Số từ")


def a_missing(ax, pan, df, an):
    miss = {c: float((df[c].str.strip() == "").mean() * 100) for c in ["listing_id", "product_name", "content", "category_name"]}
    bars = ax.bar(list(miss), list(miss.values()), color=PALETTE[3])
    for b, (k, v) in zip(bars, miss.items()):
        pan.add_tip(b, f"{k}: thiếu {v:.1f}%")
    ax.set_title("Tỷ lệ giá trị thiếu theo cột")
    ax.set_ylabel("% dòng thiếu")


def a_words(ax, pan, df, an):
    stop = _stop()
    cnt = Counter()
    for t in (df["product_name"] + " " + df["content"]).str.lower():
        cnt.update(w for w in re.findall(r"\w+", t) if len(w) > 2 and not w.isdigit() and w not in stop)
    top = cnt.most_common(20)[::-1]
    bars = ax.barh(range(len(top)), [v for _, v in top], color=PALETTE[2])
    for b, (w, v) in zip(bars, top):
        pan.add_tip(b, f"'{w}': {v:,} lần")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([w for w, _ in top], fontsize=8)
    ax.set_title("20 từ xuất hiện nhiều nhất")


def a_box(ax, pan, df, an):
    top = an["category_name"].value_counts().head(10).index
    data = [an.loc[an["category_name"] == c, "Số từ nội dung"] for c in top]
    ax.boxplot(data, vert=False, showfliers=False)
    ax.set_yticklabels([short(c, 22) for c in top], fontsize=8)
    ax.set_title("Độ dài nội dung theo danh mục")
    ax.set_xlabel("Số từ")


def a_split(ax, pan, df, an):
    ct = pd.crosstab(an["category_name"], an["split"]).reindex(columns=["train", "test"], fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).head(15).index][::-1]
    ax.barh(range(len(ct)), ct["train"], color=PALETTE[0], label="train")
    ax.barh(range(len(ct)), ct["test"], left=ct["train"], color=PALETTE[1], label="test")
    ax.set_yticks(range(len(ct)))
    ax.set_yticklabels([short(c, 26) for c in ct.index], fontsize=8)
    ax.set_title("Train / Test theo danh mục")
    ax.legend()


def a_dups(ax, pan, df, an):
    vals = {"Tên trùng": int(df["product_name"].duplicated().sum()), "Nội dung trùng": int(df["content"].duplicated().sum()),
            "Tên + nội dung trùng": int((df["product_name"] + "|" + df["content"]).duplicated().sum())}
    bars = ax.bar(list(vals), list(vals.values()), color=PALETTE[4])
    for b, (k, v) in zip(bars, vals.items()):
        pan.add_tip(b, f"{k}: {v:,} dòng")
    ax.set_title("Bài trùng lặp")
    ax.set_ylabel("Số dòng")


def _donut(ax, pan, counts, title):
    counts = counts[counts > 0]
    if len(counts) > 8:
        counts = pd.concat([counts.head(7), pd.Series({"khác": counts.iloc[7:].sum()})])
    wedges, _ = ax.pie(counts.values, startangle=90, counterclock=False, colors=PALETTE[:len(counts)],
                       wedgeprops=dict(width=0.42, edgecolor="white"))
    tot = counts.sum()
    for w, k, v in zip(wedges, counts.index, counts.values):
        pan.add_tip(w, f"{k}: {v:,} ({v / tot:.1%})")
    ax.legend(wedges, [f"{short(str(k), 18)} ({v / tot:.0%})" for k, v in zip(counts.index, counts.values)],
              fontsize=7, loc="center left", bbox_to_anchor=(0.95, 0.5), frameon=False)
    ax.set_title(title)


def a_donut_cat(ax, pan, df, an):
    _donut(ax, pan, an["category_name"].value_counts(), "Tỷ trọng danh mục")


def a_donut_split(ax, pan, df, an):
    _donut(ax, pan, an["split"].value_counts(), "Tỷ lệ Train / Test")


def a_scatter(ax, pan, df, an):
    sub = an.sample(min(len(an), 1500), random_state=0)
    cats = list(an["category_name"].value_counts().head(8).index)
    for i, c in enumerate(cats):
        g = sub[sub["category_name"] == c]
        ax.scatter(g["Số từ tên"], g["Số từ nội dung"], s=10, alpha=0.55, color=PALETTE[i % 10], label=short(c, 18))
    rest = sub[~sub["category_name"].isin(cats)]
    if len(rest):
        ax.scatter(rest["Số từ tên"], rest["Số từ nội dung"], s=10, alpha=0.4, color="#BAB0AC", label="khác")
    ax.set_xlabel("Số từ tên")
    ax.set_ylabel("Số từ nội dung")
    ax.set_title("Độ dài tên vs độ dài nội dung")
    ax.legend(fontsize=6, markerscale=1.5)
    ax.grid(alpha=0.3)


def a_brand(ax, pan, df, an):
    c = an["từ đầu tên"].value_counts()
    c = c[c.index != "khác"].head(12)[::-1]
    bars = ax.barh(range(len(c)), c.values, color=PALETTE[5])
    for b, k, v in zip(bars, c.index, c.values):
        pan.add_tip(b, f"'{k}': {v:,} bài")
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels(list(c.index), fontsize=8)
    ax.set_title("Từ đầu tên sản phẩm phổ biến (thương hiệu / loại)")


def a_heat(ax, pan, df, an):
    order = ["<20 từ", "20-49", "50-99", "100-199", "≥200"]
    ct = pd.crosstab(an["category_name"], an["nhóm độ dài nội dung"]).reindex(columns=order, fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).head(12).index]
    ax.imshow(ct.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(ct.shape[1]))
    ax.set_xticklabels(order, fontsize=8)
    ax.set_yticks(range(ct.shape[0]))
    ax.set_yticklabels([short(c, 22) for c in ct.index], fontsize=8)
    top = ct.to_numpy().max() or 1
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            ax.text(j, i, int(ct.iloc[i, j]), ha="center", va="center", fontsize=8, color="white" if ct.iloc[i, j] > 0.6 * top else "black")
    ax.set_title("Danh mục × nhóm độ dài nội dung (số bài)")


ANALYSIS_CHARTS = {"Phân bố danh mục": a_category, "Độ dài nội dung": a_len_content, "Độ dài tên sản phẩm": a_len_name,
                   "Giá trị thiếu": a_missing, "Từ xuất hiện nhiều nhất": a_words, "Độ dài nội dung theo danh mục": a_box,
                   "Train / Test theo danh mục": a_split, "Bài trùng lặp": a_dups,
                   "Tỷ trọng danh mục (donut)": a_donut_cat, "Tỷ lệ Train / Test (donut)": a_donut_split,
                   "Độ dài tên vs nội dung (scatter)": a_scatter, "Từ đầu tên phổ biến": a_brand,
                   "Danh mục × nhóm độ dài (heatmap)": a_heat}
GALLERY = ["Tỷ trọng danh mục (donut)", "Tỷ lệ Train / Test (donut)", "Độ dài nội dung", "Độ dài tên sản phẩm",
           "Độ dài nội dung theo danh mục", "Từ xuất hiện nhiều nhất", "Độ dài tên vs nội dung (scatter)",
           "Từ đầu tên phổ biến", "Danh mục × nhóm độ dài (heatmap)"]
PIVOT_ROWS = ["category_name", "split", "nhóm độ dài nội dung", "nhóm độ dài tên", "từ đầu tên"]
PIVOT_VALUES = ["Số bài", "Số từ nội dung", "Số từ tên"]
PIVOT_AGGS = ["mean", "median", "sum", "max", "min"]


class AnalysisView(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.sf = ScrollFrame(self)
        self.sf.pack(fill="both", expand=True)
        body = self.sf.body
        self.kpi_row = ttk.Frame(body, padding=(8, 8, 8, 0))
        self.kpi_row.pack(fill="x")
        self.kpis = {}
        for t in ("Số bài", "Số danh mục", "Từ TB / nội dung", "Trung vị từ", "Thiếu nội dung", "Bài trùng", "Train / Test"):
            m = metric(self.kpi_row, t)
            m.pack(side="left", padx=(0, 8))
            self.kpis[t] = m.value
        main = ttk.Frame(body, padding=8)
        main.pack(fill="both", expand=True)
        left = ttk.LabelFrame(main, text="Biểu đồ phân tích (rê chuột vào cột để xem số liệu, dùng thanh công cụ để phóng/kéo)", padding=6)
        left.pack(side="left", fill="both", expand=True)
        bar = ttk.Frame(left)
        bar.pack(fill="x")
        ttk.Label(bar, text="Biểu đồ:").pack(side="left")
        self.chart_var = tk.StringVar(value=list(ANALYSIS_CHARTS)[0])
        box = ttk.Combobox(bar, textvariable=self.chart_var, values=list(ANALYSIS_CHARTS), state="readonly", width=34)
        box.pack(side="left", padx=6)
        box.bind("<<ComboboxSelected>>", lambda e: self.draw_chart())
        self.panel = MplPanel(left, figsize=(6.4, 4.6), toolbar=True)
        self.panel.pack(fill="both", expand=True, pady=(6, 0))
        right = ttk.LabelFrame(main, text="Pivot table", padding=6)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        grid = ttk.Frame(right)
        grid.pack(fill="x")
        self.p_row, self.p_col = tk.StringVar(value=PIVOT_ROWS[0]), tk.StringVar(value="split")
        self.p_val, self.p_agg = tk.StringVar(value=PIVOT_VALUES[0]), tk.StringVar(value="mean")
        for i, (lab, var, vals) in enumerate((("Hàng:", self.p_row, PIVOT_ROWS), ("Cột:", self.p_col, ["(không)"] + PIVOT_ROWS),
                                              ("Giá trị:", self.p_val, PIVOT_VALUES), ("Hàm:", self.p_agg, PIVOT_AGGS))):
            ttk.Label(grid, text=lab).grid(row=i // 2, column=(i % 2) * 2, sticky="e", padx=4, pady=2)
            cb = ttk.Combobox(grid, textvariable=var, values=vals, state="readonly", width=22)
            cb.grid(row=i // 2, column=(i % 2) * 2 + 1, padx=4, pady=2)
            cb.bind("<<ComboboxSelected>>", lambda e: self.draw_pivot())
        self.pivot_holder = ttk.Frame(right, height=230)
        self.pivot_holder.pack(fill="x", pady=6)
        self.pivot_holder.pack_propagate(False)
        self.pivot_panel = MplPanel(right, figsize=(5.6, 3.4))
        self.pivot_panel.pack(fill="both", expand=True)
        tbl = ttk.LabelFrame(body, text="Bảng thống kê", padding=6)
        tbl.pack(fill="x", padx=8, pady=(0, 8))
        specs = [("Thống kê theo danh mục", ["category_name", "Số bài", "%", "Từ TB", "Trung vị", "Train", "Test"], [190, 60, 55, 60, 65, 55, 55]),
                 ("Thống kê mô tả độ dài (số từ)", ["Chỉ số", "Nội dung", "Tên sản phẩm"], [110, 110, 120]),
                 ("20 từ phổ biến nhất", ["Từ", "Số lần", "Số bài chứa", "% bài"], [120, 80, 90, 70]),
                 ("Chất lượng dữ liệu theo cột", ["Cột", "Thiếu", "% thiếu", "Giá trị khác nhau", "Dòng trùng"], [110, 60, 70, 140, 100])]
        self.tables = []
        for i, (title, cols, widths) in enumerate(specs):
            box = ttk.LabelFrame(tbl, text=title, padding=4)
            box.grid(row=i // 2, column=i % 2, sticky="nsew", padx=4, pady=4)
            t = make_table(box, cols, widths, height=9)
            t.container.pack(fill="both", expand=True)
            self.tables.append(t)
        tbl.columnconfigure(0, weight=1)
        tbl.columnconfigure(1, weight=1)
        gal = ttk.LabelFrame(body, text="Thư viện biểu đồ (tự cập nhật theo dữ liệu đang chọn)", padding=6)
        gal.pack(fill="x", padx=8, pady=(0, 10))
        self.gallery = []
        for i, name in enumerate(GALLERY):
            p = MplPanel(gal, figsize=(4.4, 3.0))
            p.grid(row=i // 3, column=i % 3, sticky="nsew", padx=3, pady=3)
            self.gallery.append((name, p))
        for c in range(3):
            gal.columnconfigure(c, weight=1)
        self.an = None
        self.refresh()

    def fill_tables(self):
        df, an = self.app.ds.df, self.an
        total = len(an)
        g = an.groupby("category_name")
        cat = pd.DataFrame({"n": g.size(), "avg": g["Số từ nội dung"].mean(), "med": g["Số từ nội dung"].median(),
                            "train": g["split"].apply(lambda x: (x == "train").sum()), "test": g["split"].apply(lambda x: (x == "test").sum())})
        cat = cat.sort_values("n", ascending=False)
        fill_table(self.tables[0], [(k, f"{int(r.n):,}", f"{r.n / total:.1%}", f"{r.avg:.1f}", f"{r.med:.0f}", f"{int(r.train):,}", f"{int(r.test):,}")
                                    for k, r in cat.iterrows()])
        d = an[["Số từ nội dung", "Số từ tên"]].describe()
        names = {"count": "Số bài", "mean": "Trung bình", "std": "Độ lệch chuẩn", "min": "Nhỏ nhất", "25%": "Q1 (25%)",
                 "50%": "Trung vị", "75%": "Q3 (75%)", "max": "Lớn nhất"}
        fill_table(self.tables[1], [(names[i], f"{d.loc[i, 'Số từ nội dung']:,.1f}", f"{d.loc[i, 'Số từ tên']:,.1f}") for i in names])
        stop = _stop()
        freq, docs = Counter(), Counter()
        for t in (df["product_name"] + " " + df["content"]).str.lower():
            ws = [w for w in re.findall(r"\w+", t) if len(w) > 2 and not w.isdigit() and w not in stop]
            freq.update(ws)
            docs.update(set(ws))
        fill_table(self.tables[2], [(w, f"{c:,}", f"{docs[w]:,}", f"{docs[w] / total:.1%}") for w, c in freq.most_common(20)])
        rows = []
        for col in ("listing_id", "product_name", "content", "category_name"):
            miss = int((df[col].str.strip() == "").sum())
            rows.append((col, f"{miss:,}", f"{miss / total:.1%}", f"{df[col].nunique():,}", f"{int(df[col].duplicated().sum()):,}"))
        fill_table(self.tables[3], rows)

    def refresh(self):
        df = self.app.ds.df
        self.an = analysis_frame(df)
        an = self.an
        dup = int((df["product_name"] + "|" + df["content"]).duplicated().sum())
        c = df["split"].value_counts()
        vals = {"Số bài": f"{len(df):,}", "Số danh mục": str(df.loc[df["category_name"] != "", "category_name"].nunique()),
                "Từ TB / nội dung": f"{an['Số từ nội dung'].mean():.1f}", "Trung vị từ": f"{an['Số từ nội dung'].median():.0f}",
                "Thiếu nội dung": f"{(df['content'].str.strip() == '').mean():.1%}", "Bài trùng": f"{dup:,}",
                "Train / Test": f"{c.get('train', 0):,} / {c.get('test', 0):,}"}
        for k, v in vals.items():
            self.kpis[k].configure(text=v)
        self.draw_chart()
        self.draw_pivot()
        self.fill_tables()
        for name, panel in self.gallery:
            fn = ANALYSIS_CHARTS[name]
            panel.draw(lambda ax, p, fn=fn: fn(ax, p, self.app.ds.df, self.an))

    def draw_chart(self):
        fn = ANALYSIS_CHARTS[self.chart_var.get()]
        self.panel.draw(lambda ax, p: fn(ax, p, self.app.ds.df, self.an))

    def draw_pivot(self):
        an, row, col, val, agg = self.an, self.p_row.get(), self.p_col.get(), self.p_val.get(), self.p_agg.get()
        if col == row:
            col = "(không)"
        if val == "Số bài":
            piv = pd.crosstab(an[row], an[col]) if col != "(không)" else an[row].value_counts().sort_index().to_frame("Số bài")
        else:
            piv = (an.pivot_table(index=row, columns=col, values=val, aggfunc=agg) if col != "(không)"
                   else an.groupby(row)[val].agg(agg).to_frame(f"{agg} {val}"))
        piv = piv.round(2)
        piv = piv.loc[piv.sum(axis=1).sort_values(ascending=False).index] if val == "Số bài" else piv
        for w in self.pivot_holder.winfo_children():
            w.destroy()
        cols = [row] + [str(c) for c in piv.columns]
        tree = make_table(self.pivot_holder, cols, [170] + [90] * (len(cols) - 1), height=8)
        tree.container.pack(fill="both", expand=True)
        fill_table(tree, [(i, *r) for i, r in zip(piv.index, piv.itertuples(index=False))])

        def draw(ax, p):
            sub = piv.head(12).iloc[:, :8]
            sub.plot(kind="bar", stacked=(val == "Số bài"), ax=ax, color=PALETTE[:len(sub.columns)], width=0.8)
            ax.set_xticklabels([short(str(i), 16) for i in sub.index], rotation=30, ha="right", fontsize=8)
            ax.set_xlabel("")
            ax.set_title(f"Pivot: {val}" + ("" if val == "Số bài" else f" ({agg})") + f" theo {row}")
            ax.legend(fontsize=7)
        self.pivot_panel.draw(draw)


# ---------------------------------------------------------------------------
# Trang 3: Phương pháp & đánh giá (chạy thuật toán + biểu đồ so sánh)
# ---------------------------------------------------------------------------
METHOD_INFO = [
    ("Vector hóa", "TF-IDF", "Unigram + bigram sau khi tách từ tiếng Việt; fit trên tập train."),
    ("Vector hóa", "Word2Vec", "Skip-gram huấn luyện trên train, vector bài = trung bình vector từ."),
    ("Vector hóa", "PhoBERT", "Vietnamese Bi-Encoder (768 chiều) mã hóa nguyên câu; cần sentence-transformers."),
    ("Phân cụm", "K-Means", "k-means++ trên vector đã chuẩn hóa."),
    ("Phân cụm", "Agglomerative", "Average linkage, khoảng cách cosine."),
    ("Phân cụm", "K-Medoids", "Tâm cụm là một bài thật, khoảng cách cosine."),
    ("Chỉ số", "Compactness ↓", "Khoảng cách cosine trung bình trong cụm – càng thấp càng chặt."),
    ("Chỉ số", "Separation ↑", "Khoảng cách trung bình giữa các cụm – càng cao càng tách."),
    ("Chỉ số", "Silhouette ↑", "(b−a)/max(a,b) theo cosine; chọn cấu hình có Silhouette cao nhất, hòa thì k nhỏ hơn."),
    ("Chỉ số", "Purity / NMI / ARI ↑", "So cụm với category_name (nếu dữ liệu có danh mục)."),
    ("Chỉ số", "Đúng test ↑", "Gán bài test vào cụm gần nhất, đổi sang danh mục chiếm nhiều nhất của cụm, so với category_name."),
]
METRIC_COLS = [("Vector hóa", "vectorization"), ("Thuật toán", "algorithm"), ("k", "k"), ("Compactness", "compactness_cosine"),
               ("Separation", "separation_cosine"), ("Silhouette", "silhouette_cosine"), ("% sil. âm", "negative_silhouette_rate"),
               ("Purity", "purity"), ("NMI", "nmi"), ("Đúng test", "test_accuracy"), ("Giây", "elapsed_seconds"), ("Trạng thái", "status")]


def metrics_rows(m):
    rows = []
    for r in m.sort_values(["vectorization", "algorithm", "k"]).itertuples(index=False):
        d = r._asdict()
        out = []
        for _, c in METRIC_COLS:
            v = d.get(c)
            if c == "vectorization":
                v = VEC_NAMES.get(v, v)
            elif c == "algorithm":
                v = ALGO_NAMES.get(v, v)
            elif c == "status":
                v = "ok" if v == "ok" else f"lỗi: {short(d.get('error', ''), 400)}"
            elif c in ("negative_silhouette_rate", "test_accuracy", "purity") and pd.notna(v):
                v = f"{v:.1%}"
            elif isinstance(v, float):
                v = fmt(v)
            out.append(v)
        rows.append(out)
    return rows


class EvalView(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.sf = ScrollFrame(self)
        self.sf.pack(fill="both", expand=True)
        body = self.sf.body
        self.q = queue.Queue()
        self.running = False
        run = ttk.LabelFrame(body, text="Chạy thuật toán trên dữ liệu đang chọn", padding=8)
        run.pack(fill="x", padx=8, pady=(8, 4))
        self.ds_label = ttk.Label(run, text="", font=(FONT, 10, "bold"))
        self.ds_label.grid(row=0, column=0, columnspan=8, sticky="w")
        self.vec_vars = {k: tk.BooleanVar(value=(k != "phobert" or phobert_available() or phobert_cached())) for k in VEC_NAMES}
        self.algo_vars = {k: tk.BooleanVar(value=True) for k in ALGO_NAMES}
        self.vec_labels = {}
        for i, k in enumerate(VEC_NAMES):
            if i == 0:
                ttk.Label(run, text="Vector hóa:").grid(row=1, column=0, sticky="w", pady=2)
            ttk.Checkbutton(run, text=VEC_NAMES[k], variable=self.vec_vars[k]).grid(row=1 + i, column=1, sticky="w", padx=4)
            ttk.Button(run, text="Thêm file…", width=11, command=lambda m=k: self.add_vector_file(m)).grid(row=1 + i, column=2, padx=2, pady=1)
            ttk.Button(run, text="✕", width=2, command=lambda m=k: self.remove_vector_file(m)).grid(row=1 + i, column=3, padx=(0, 2))
            lab = ttk.Label(run, text="", foreground="#555555", width=34)
            lab.grid(row=1 + i, column=4, sticky="w", padx=4)
            self.vec_labels[k] = lab
        ttk.Label(run, text="Thuật toán:").grid(row=4, column=0, sticky="w", pady=4)
        for i, k in enumerate(ALGO_NAMES):
            ttk.Checkbutton(run, text=ALGO_NAMES[k], variable=self.algo_vars[k]).grid(row=4, column=1 + i, columnspan=1, sticky="w", padx=4)
        ttk.Label(run, text="k từ").grid(row=1, column=5, padx=(16, 2))
        self.k_from, self.k_to, self.seed = tk.IntVar(value=2), tk.IntVar(value=10), tk.IntVar(value=0)
        ttk.Spinbox(run, from_=2, to=50, textvariable=self.k_from, width=5).grid(row=1, column=6)
        ttk.Label(run, text="đến").grid(row=1, column=7, padx=2)
        ttk.Spinbox(run, from_=2, to=50, textvariable=self.k_to, width=5).grid(row=1, column=8)
        ttk.Label(run, text="Seed").grid(row=2, column=5, padx=(16, 2))
        ttk.Spinbox(run, from_=0, to=9999, textvariable=self.seed, width=5).grid(row=2, column=6)
        self.btn = ttk.Button(run, text="▶ Chạy thuật toán", command=self.start)
        self.btn.grid(row=1, column=9, rowspan=2, padx=16, pady=(0, 3), sticky="nsew")
        self.stop_btn = ttk.Button(run, text="■ Dừng", command=self.stop, state="disabled")
        self.stop_btn.grid(row=3, column=9, rowspan=2, padx=16, pady=(3, 0), sticky="nsew")
        self.cancel = threading.Event()
        self.progress = ttk.Progressbar(run, mode="determinate", length=260)
        self.progress.grid(row=5, column=0, columnspan=5, sticky="w", pady=(6, 0))
        self.status = ttk.Label(run, text="File bạn thêm được ưu tiên dùng; thiếu thư viện thì tìm file có sẵn, không có thì báo cần thêm file.", wraplength=520, justify="left")
        self.status.grid(row=5, column=5, columnspan=5, sticky="w", pady=(6, 0))
        self.log_text = tk.Text(run, height=5, font=("Consolas", 9), state="disabled")
        self.log_text.grid(row=6, column=0, columnspan=10, sticky="ew", pady=(6, 0))
        run.columnconfigure(9, weight=1)

        info = ttk.LabelFrame(body, text="Phương pháp và chỉ số đánh giá", padding=6)
        info.pack(fill="x", padx=8, pady=4)
        t = make_table(info, ["Nhóm", "Tên", "Mô tả"], [90, 140, 760], height=6)
        t.container.pack(fill="x")
        fill_table(t, METHOD_INFO)

        res = ttk.LabelFrame(body, text="Kết quả đánh giá", padding=6)
        res.pack(fill="both", expand=True, padx=8, pady=4)
        bar = ttk.Frame(res)
        bar.pack(fill="x")
        ttk.Label(bar, text="Lần chạy của dữ liệu này:").pack(side="left")
        self.sess_var = tk.StringVar()
        self.sess_box = ttk.Combobox(bar, textvariable=self.sess_var, state="readonly", width=70)
        self.sess_box.pack(side="left", padx=6)
        self.sess_box.bind("<<ComboboxSelected>>", lambda e: self.show_session())
        self.sess_ids = []
        self.table = make_table(res, [c for c, _ in METRIC_COLS], [100, 100, 40, 90, 90, 90, 80, 70, 70, 80, 60, 520], height=9)
        self.table.container.pack(fill="x", pady=6)
        self.err_label = ttk.Label(res, text="", foreground="#B00020", wraplength=1150, justify="left")
        self.err_label.pack(anchor="w")
        grid = ttk.Frame(res)
        grid.pack(fill="both", expand=True)
        self.panels = []
        for i in range(len(EVAL_CHARTS)):
            p = MplPanel(grid, figsize=(5.4, 3.1))
            p.grid(row=i // 2, column=i % 2, sticky="nsew", padx=3, pady=3)
            self.panels.append(p)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        self.refresh()
        self._poll_id = self.after(200, self.poll)

    # ----- file vector người dùng thêm -----
    def add_vector_file(self, method):
        ds = self.app.ds
        path = filedialog.askopenfilename(title=f"Chọn file vector {VEC_NAMES[method]} (số bài × số chiều)",
                                          filetypes=[("File vector", "*.npy *.npz *.csv"), ("Tất cả", "*.*")])
        if not path:
            return
        try:
            load_vector_file(path, ds.df)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("File vector không hợp lệ", str(exc))
            return
        USER_VEC_DIR.mkdir(parents=True, exist_ok=True)
        for old in user_vector_files(ds, method):
            old.unlink()
        shutil.copy2(path, USER_VEC_DIR / f"{ds.key}_{method}{Path(path).suffix.lower()}")
        self.refresh_vec_labels()

    def remove_vector_file(self, method):
        for old in user_vector_files(self.app.ds, method):
            old.unlink()
        self.refresh_vec_labels()

    def refresh_vec_labels(self):
        for k, lab in self.vec_labels.items():
            f = user_vector_files(self.app.ds, k)
            lab.configure(text=f"✔ {f[0].name.split('_', 1)[1]}" if f else "(chưa có file – tự tính / tìm file có sẵn)",
                          foreground="#1B7F3B" if f else "#777777")

    # ----- chạy -----
    def log(self, text):
        self.q.put(("log", text))

    def start(self):
        if self.running:
            return
        vecs = [k for k, v in self.vec_vars.items() if v.get()]
        algos = [k for k, v in self.algo_vars.items() if v.get()]
        try:
            k1, k2, seed = int(self.k_from.get()), int(self.k_to.get()), int(self.seed.get())
        except tk.TclError:
            messagebox.showwarning("Tham số", "k và seed phải là số nguyên.")
            return
        if not vecs or not algos or k1 > k2 or k1 < 2:
            messagebox.showwarning("Tham số", "Hãy chọn ít nhất 1 cách vector hóa, 1 thuật toán và k hợp lệ (k ≥ 2, từ ≤ đến).")
            return
        ds = DataSet(self.app.ds.name, self.app.ds.source, self.app.ds.df.copy())
        self.running = True
        self.cancel = threading.Event()
        self.stop_btn.configure(state="normal")
        self.status.configure(text="Đang chạy… xem nhật ký bên dưới (PhoBERT thật có thể mất vài phút)")
        self.btn.configure(state="disabled")
        self.progress.configure(value=0, maximum=len(vecs) * len(algos) * (k2 - k1 + 1))
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

        def work():
            try:
                sid = run_session(ds, vecs, algos, list(range(k1, k2 + 1)), seed, self.log,
                                  lambda d, t: self.q.put(("prog", d)), self.cancel)
                self.q.put(("done", sid))
            except RunCancelled:
                self.q.put(("cancelled", ""))
            except BaseException as exc:  # noqa: BLE001
                write_error_log(traceback.format_exc())
                self.q.put(("error", f"{type(exc).__name__}: {exc}\n(Chi tiết: {ERROR_LOG})"))
        threading.Thread(target=work, daemon=True).start()

    def stop(self):
        if self.running and not self.cancel.is_set():
            self.cancel.set()
            self.stop_btn.configure(state="disabled")
            self.status.configure(text="Đang dừng… chờ bước hiện tại kết thúc (kết quả lần chạy này sẽ không được lưu)")
            self.log("■ Đã yêu cầu dừng.")

    def poll(self):
        try:
            self._drain()
        except Exception:  # noqa: BLE001
            write_error_log(traceback.format_exc())
        finally:
            self._poll_id = self.after(200, self.poll)

    def _drain(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.log_text.configure(state="normal")
                    self.log_text.insert("end", val + "\n")
                    self.log_text.see("end")
                    self.log_text.configure(state="disabled")
                elif kind == "prog":
                    self.progress.configure(value=val)
                elif kind in ("done", "error", "cancelled"):
                    self.running = False
                    self.btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")
                    if kind == "cancelled":
                        self.progress.configure(value=0)
                        self.status.configure(text="Đã dừng – lần chạy này không được lưu vào Lịch sử")
                        self.log_text.configure(state="normal")
                        self.log_text.insert("end", "■ Đã dừng.\n")
                        self.log_text.see("end")
                        self.log_text.configure(state="disabled")
                    elif kind == "error":
                        self.status.configure(text="Có lỗi khi chạy")
                        messagebox.showerror("Lỗi chạy thuật toán", val)
                    else:
                        self.status.configure(text="Hoàn tất – đã ghi vào trang Lịch sử")
                        self.app.refresh_history()
                        self.refresh(select=val)
        except queue.Empty:
            pass

    # ----- hiển thị -----
    def refresh(self, select=None):
        ds = self.app.ds
        self.ds_label.configure(text=f"Dữ liệu: {ds.name}  ({ds.source_label}) – {len(ds.df):,} bài, "
                                     f"train {(ds.df['split'] == 'train').sum():,} / test {(ds.df['split'] == 'test').sum():,}")
        self.refresh_vec_labels()
        sess = [m for m in list_sessions() if m["session_id"].endswith("_" + ds.key)]
        self.sess_ids = [m["session_id"] for m in sess]
        self.sess_box.configure(values=[f"{m['created_at']} · tốt nhất {m['best_label']} (sil {m['best_silhouette']:.3f})" for m in sess])
        if self.sess_ids:
            idx = self.sess_ids.index(select) if select in self.sess_ids else 0
            self.sess_box.current(idx)
        else:
            self.sess_var.set("")
        self.show_session()

    def show_session(self):
        i = self.sess_box.current()
        if i < 0 or not self.sess_ids:
            fill_table(self.table, [])
            self.err_label.configure(text="")
            for p in self.panels:
                p.draw(None, message="Chưa có kết quả cho dữ liệu này.\nBấm 'Chạy thuật toán' để bắt đầu.")
            return
        m = read_hist(self.sess_ids[i], "metrics.csv")
        fill_table(self.table, metrics_rows(m))
        bad = m[m["status"] != "ok"]
        msgs = list(dict.fromkeys(bad["error"].astype(str)))[:4]
        self.err_label.configure(text="" if bad.empty else f"{len(bad)} cấu hình bị lỗi:\n• " + "\n• ".join(msgs))
        for p, ch in zip(self.panels, EVAL_CHARTS):
            p.draw(lambda ax, pan, ch=ch: ch(ax, pan, m))


# ---------------------------------------------------------------------------
# Trang 4: Lịch sử
# ---------------------------------------------------------------------------
HIST_COLS = ["Thời gian", "Tên dữ liệu", "Nguồn", "Số bài", "Train / Test", "Cấu hình (ok/tổng)", "Cấu hình tốt nhất", "Silhouette", "Đúng test"]


class HistoryView(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=8)
        self.app = app
        ttk.Label(self, wraplength=1100, justify="left",
                  text="Mỗi dòng là một lần chạy thuật toán đã lưu. Bấm vào dòng để mở trang \"Dashboard <tên dữ liệu>\" "
                       "(màu xanh dương nhạt); bấm lại đúng dòng đó hoặc nút ✕ trên tab xanh để tắt. Bấm \"🗑 Xóa\" ở đầu dòng "
                       "để xóa hẳn lần chạy đó khỏi lịch sử. Thoát app thì các tab xanh tự đóng, lịch sử vẫn được giữ.").pack(anchor="w")
        self.tree = make_table(self, HIST_COLS, [150, 230, 80, 70, 110, 150, 250, 90, 90], height=16)
        self.tree.configure(show="tree headings")
        self.tree.column("#0", width=80, stretch=False, anchor="center")
        self.tree.heading("#0", text="Xóa")
        self.tree.container.pack(fill="both", expand=True, pady=8)
        self.tree.tag_configure("opened", background="#CFE6FA")
        self.tree.bind("<Button-1>", self.on_click)
        self.refresh()

    def refresh(self):
        sess = list_sessions()
        rows = [(m["created_at"], m["dataset_name"], "Mẫu" if m["source"] == "sample" else "Thêm", f"{m['n_rows']:,}",
                 f"{m['n_train']:,} / {m['n_test']:,}", f"{m['n_ok']}/{m['n_configs']}", m["best_label"],
                 fmt(m["best_silhouette"]), "-" if m.get("best_test_accuracy") is None else f"{m['best_test_accuracy']:.1%}")
                for m in sess]
        fill_table(self.tree, rows, iids=[m["session_id"] for m in sess])
        for iid in self.tree.get_children():
            self.tree.item(iid, text="🗑 Xóa")
        self.mark_opened()

    def mark_opened(self):
        for iid in self.tree.get_children():
            self.tree.item(iid, tags=("opened",) if f"dash:{iid}" in self.app.host.tabs else ())

    def on_click(self, event):
        region = self.tree.identify_region(event.x, event.y)
        iid = self.tree.identify_row(event.y)
        if not iid:
            return
        if region == "tree" or (region == "cell" and self.tree.identify_column(event.x) == "#0"):
            self.delete_session(iid)
            return "break"
        if region == "cell":
            self.app.toggle_dashboard(iid)
            self.mark_opened()

    def delete_session(self, sid):
        meta = next((m for m in list_sessions() if m["session_id"] == sid), None)
        name = f"{meta['dataset_name']} ({meta['created_at']})" if meta else sid
        if not messagebox.askyesno("Xóa lịch sử", f"Xóa hẳn lần chạy:\n{name}\n\nThao tác này không hoàn tác được."):
            return
        self.app.host.remove(f"dash:{sid}")
        shutil.rmtree(HISTORY_DIR / sid, ignore_errors=True)
        self.app.refresh_history()
        if "eval" in self.app.views:
            self.app.views["eval"].refresh()


# ---------------------------------------------------------------------------
# Trang động: Dashboard <tên dữ liệu> của một lần chạy (nền xanh dương nhạt)
# ---------------------------------------------------------------------------
class SessionDashboard(ttk.Frame):
    def __init__(self, parent, sid):
        super().__init__(parent, style="Blue.TFrame")
        self.sf = ScrollFrame(self, style="Blue.TFrame")
        self.sf.pack(fill="both", expand=True)
        body = self.sf.body
        self.meta = json.loads((HISTORY_DIR / sid / "meta.json").read_text(encoding="utf-8"))
        self.ds = read_hist(sid, "dataset.csv")
        self.m = read_hist(sid, "metrics.csv")
        self.lab = read_hist(sid, "labels.csv")
        self.kw = read_hist(sid, "keywords.csv")
        meta = self.meta
        ttk.Label(body, text=f"Dashboard – {meta['dataset_name']}", font=(FONT, 15, "bold"), style="Blue.TLabel").pack(anchor="w", padx=10, pady=(10, 0))
        ttk.Label(body, style="Blue.TLabel",
                  text=f"Lần chạy {meta['created_at']} · {('Dữ liệu mẫu' if meta['source'] == 'sample' else 'Dữ liệu thêm')} · "
                       f"seed {meta['seed']} · k = {min(meta['k_values'])}–{max(meta['k_values'])} · "
                       f"vector hóa: {', '.join(VEC_NAMES[v] for v in meta['vectorizations'])} · "
                       f"thuật toán: {', '.join(ALGO_NAMES[a] for a in meta['algorithms'])}").pack(anchor="w", padx=10)
        row = ttk.Frame(body, style="Blue.TFrame")
        row.pack(fill="x", padx=10, pady=8)
        acc = meta.get("best_test_accuracy")
        for t, v in (("Số bài", f"{meta['n_rows']:,}"), ("Train / Test", f"{meta['n_train']:,} / {meta['n_test']:,}"),
                     ("Số danh mục", str(meta["n_categories"] or "-")), ("Cấu hình ok/tổng", f"{meta['n_ok']}/{meta['n_configs']}"),
                     ("Tốt nhất", meta["best_label"]), ("Silhouette", fmt(meta["best_silhouette"])),
                     ("Đúng test", "-" if acc is None else f"{acc:.1%}")):
            mt = metric(row, t, "Blue.")
            mt.value.configure(text=v)
            mt.pack(side="left", padx=(0, 8))

        grid = ttk.Frame(body, style="Blue.TFrame")
        grid.pack(fill="x", padx=10)
        m = self.m
        charts = [ch_silhouette_k, ch_heat, ch_comp_sep, ch_purity_k, ch_test_acc, ch_best_bar]
        for i, ch in enumerate(charts):
            p = MplPanel(grid, figsize=(5.4, 3.0), style="Blue.TFrame")
            p.grid(row=i // 2, column=i % 2, sticky="nsew", padx=3, pady=3)
            p.draw(lambda ax, pan, ch=ch: ch(ax, pan, m))
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        det = ttk.LabelFrame(body, text="Chi tiết một cấu hình", padding=8, style="Blue.TLabelframe")
        det.pack(fill="x", padx=10, pady=8)
        ok = m[m["status"] == "ok"].sort_values(["vectorization", "algorithm", "k"])
        self.keys = list(ok["config_key"])
        names = [f"{VEC_NAMES[r.vectorization]} · {ALGO_NAMES[r.algorithm]} · k={r.k}" for r in ok.itertuples()]
        bar = ttk.Frame(det, style="Blue.TFrame")
        bar.pack(fill="x")
        ttk.Label(bar, text="Cấu hình:", style="Blue.TLabel").pack(side="left")
        self.cfg_var = tk.StringVar()
        self.cfg_box = ttk.Combobox(bar, textvariable=self.cfg_var, values=names, state="readonly", width=40)
        self.cfg_box.pack(side="left", padx=6)
        self.cfg_box.bind("<<ComboboxSelected>>", lambda e: self.show_config())
        self.cfg_box.current(self.keys.index(meta["best_config"]) if meta["best_config"] in self.keys else 0)
        pr = ttk.Frame(det, style="Blue.TFrame")
        pr.pack(fill="x", pady=4)
        self.p_size = MplPanel(pr, figsize=(4.6, 3.0), style="Blue.TFrame")
        self.p_size.pack(side="left", fill="both", expand=True)
        self.p_mix = MplPanel(pr, figsize=(6.2, 3.0), style="Blue.TFrame")
        self.p_mix.pack(side="left", fill="both", expand=True)
        ttk.Label(det, text="Các cụm: số bài, danh mục chiếm nhiều nhất, từ khóa nổi bật", style="Blue.TLabel", font=(FONT, 10, "bold")).pack(anchor="w")
        self.t_cluster = make_table(det, ["Cụm", "Số bài (train)", "Danh mục chủ đạo", "Tỷ lệ", "Từ khóa nổi bật"], [50, 100, 200, 70, 560], height=6)
        self.t_cluster.container.pack(fill="x", pady=4)
        self.lbl_test = ttk.Label(det, text="", style="Blue.TLabel", font=(FONT, 10, "bold"))
        self.lbl_test.pack(anchor="w")
        self.t_test = make_table(det, ["listing_id", "product_name", "category_name (thật)", "Cụm dự đoán", "Danh mục suy ra", "Kết quả"],
                                 [100, 330, 170, 90, 170, 70], height=8)
        self.t_test.container.pack(fill="x", pady=4)

        full = ttk.LabelFrame(body, text="Toàn bộ chỉ số các cấu hình", padding=8, style="Blue.TLabelframe")
        full.pack(fill="x", padx=10, pady=(0, 12))
        t = make_table(full, [c for c, _ in METRIC_COLS], [100, 100, 40, 90, 90, 90, 80, 70, 70, 80, 60, 520], height=10)
        t.container.pack(fill="x")
        fill_table(t, metrics_rows(m))
        self.show_config()

    def show_config(self):
        key = self.keys[self.cfg_box.current()]
        lab = self.lab[self.lab["config_key"] == key]
        tr = lab[lab["split"] == "train"].merge(self.ds[["listing_id", "category_name"]], on="listing_id", how="left")
        sizes = tr["cluster_id"].value_counts().sort_index()

        def d_size(ax, pan):
            bars = ax.bar([str(c) for c in sizes.index], sizes.values, color=PALETTE[0])
            for b, c, v in zip(bars, sizes.index, sizes.values):
                pan.add_tip(b, f"Cụm {c}: {v:,} bài")
            ax.set_title("Kích thước các cụm (train)")
            ax.set_xlabel("Cụm")
            ax.set_ylabel("Số bài")
        self.p_size.draw(d_size)
        known = tr[tr["category_name"].fillna("") != ""]
        if known.empty:
            self.p_mix.draw(None, message="Dữ liệu không có category_name\nnên không vẽ cơ cấu danh mục.")
            dom = {}
        else:
            ct = pd.crosstab(known["cluster_id"], known["category_name"])
            dom = ct.idxmax(axis=1).to_dict()

            def d_mix(ax, pan):
                share = ct.div(ct.sum(axis=1), axis=0)
                im = ax.imshow(share.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=1)
                ax.set_xticks(range(ct.shape[1]))
                ax.set_xticklabels([short(c, 14) for c in ct.columns], rotation=35, ha="right", fontsize=7)
                ax.set_yticks(range(ct.shape[0]))
                ax.set_yticklabels([f"Cụm {c}" for c in ct.index], fontsize=8)
                ax.set_title("Cơ cấu danh mục trong từng cụm")
                if ct.shape[0] * ct.shape[1] <= 80:
                    for i in range(ct.shape[0]):
                        for j in range(ct.shape[1]):
                            if share.iloc[i, j] >= 0.05:
                                ax.text(j, i, f"{share.iloc[i, j]:.0%}", ha="center", va="center", fontsize=7)
            self.p_mix.draw(d_mix)
        kws = self.kw[self.kw["config_key"] == key]
        rows = []
        for c, n in sizes.items():
            top = kws[kws["cluster_id"] == c].sort_values("weight", ascending=False)["keyword"].head(8)
            share = ""
            if c in dom:
                g = known[known["cluster_id"] == c]
                share = f"{(g['category_name'] == dom[c]).mean():.0%}"
            rows.append((c, n, dom.get(c, "-"), share, ", ".join(top)))
        fill_table(self.t_cluster, rows)
        te = lab[lab["split"] == "test"].merge(self.ds[["listing_id", "product_name", "category_name"]], on="listing_id", how="left")
        out, hit, tot = [], 0, 0
        for r in te.itertuples():
            guess = dom.get(r.cluster_id, "")
            real = r.category_name if isinstance(r.category_name, str) else ""
            res = "-" if not real or not guess else ("✓ đúng" if guess == real else "✗ sai")
            if res != "-":
                tot += 1
                hit += res.startswith("✓")
            out.append((r.listing_id, r.product_name, real or "(chưa có)", r.cluster_id, guess or "-", res))
        self.lbl_test.configure(text=("Kiểm tra tập test: " + (f"{hit}/{tot} bài đúng ({hit / tot:.1%})" if tot else "không có bài test có danh mục")))
        fill_table(self.t_test, out[:MAX_ROWS])


# ---------------------------------------------------------------------------
# Ứng dụng
# ---------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Phân cụm bài đăng sản phẩm tiếng Việt")
        self.geometry("1280x800")
        self.minsize(1000, 640)
        st = ttk.Style(self)
        st.theme_use("clam" if "clam" in st.theme_names() else "default")
        st.configure("Treeview", rowheight=24)
        st.configure("Blue.TFrame", background=BLUE_BG)
        st.configure("Blue.TLabel", background=BLUE_BG)
        st.configure("Blue.TLabelframe", background=BLUE_BG)
        st.configure("Blue.TLabelframe.Label", background=BLUE_BG)
        self.datasets = {"sample": load_sample(), "added": None}
        if self.datasets["sample"] is not None:
            d = self.datasets["sample"]
            d.df = assign_test(d.df, default_test_count(len(d.df)), seed=42)
        self.source = tk.StringVar(value="sample" if self.datasets["sample"] is not None else "added")
        self.views = {}
        self._crash_fh = None
        cleanup_temp(final=False)          # dọn phần tạm còn sót từ lần mở trước (không đụng Lịch sử)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        try:
            HISTORY_DIR.mkdir(parents=True, exist_ok=True)
            self._crash_fh = open(HISTORY_DIR / "_crash_trace.log", "a")
            faulthandler.enable(self._crash_fh)
        except Exception:  # noqa: BLE001
            pass

        ttk.Label(self, text="Phân cụm bài đăng / comment sản phẩm tiếng Việt", font=(FONT, 15, "bold")).pack(anchor="w", padx=12, pady=(10, 2))
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=12, pady=(0, 6))
        ttk.Label(bar, text="Nguồn dữ liệu:").pack(side="left")
        ttk.Radiobutton(bar, text="Dữ liệu mẫu", variable=self.source, value="sample", command=self.on_source).pack(side="left", padx=6)
        ttk.Radiobutton(bar, text="Dữ liệu thêm", variable=self.source, value="added", command=self.on_source).pack(side="left", padx=6)
        ttk.Button(bar, text="Chọn file dữ liệu thêm…", command=self.open_added).pack(side="left", padx=8)
        self.info = ttk.Label(bar, text="")
        self.info.pack(side="left", padx=8)

        self.host = TabHost(self)
        self.host.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.host.on_close = lambda key: self.refresh_history_marks()
        for key, title, cls in (("overview", "Danh mục sản phẩm", OverviewView), ("analysis", "Dashboard phân tích dữ liệu", AnalysisView),
                                ("eval", "Phương pháp & đánh giá", EvalView), ("history", "Lịch sử", HistoryView)):
            self.host.add(key, title, lambda parent, k=key, c=cls: self.make_view(k, c, parent))
        self.host.select("overview")
        self.restore_dashboards()
        self.update_info()

    def report_callback_exception(self, exc, val, tb):
        text = "".join(traceback.format_exception(exc, val, tb))
        write_error_log(text)
        messagebox.showerror("Lỗi giao diện", f"{exc.__name__}: {val}\n\nChi tiết đã ghi vào:\n{ERROR_LOG}")

    # ----- dữ liệu -----
    @property
    def ds(self):
        return self.datasets[self.source.get()]

    def make_view(self, key, cls, parent):
        view = cls(parent, self)
        self.views[key] = view
        return view

    def update_info(self):
        d = self.ds
        self.info.configure(text="" if d is None else f"{d.name} – {len(d.df):,} bài")

    def on_source(self):
        if self.ds is None:
            if not self.open_added():
                self.source.set("sample")
                return
        self.refresh_views()

    def open_added(self):
        path = filedialog.askopenfilename(title="Chọn file dữ liệu thêm", filetypes=[("Bảng dữ liệu", "*.csv *.xlsx *.xls *.tsv *.txt"), ("Tất cả", "*.*")])
        if not path:
            return False
        try:
            raw = read_table(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Không đọc được file", str(exc))
            return False
        dlg = MappingDialog(self, list(raw.columns), guess_mapping(raw), Path(path).name)
        if dlg.result is None:
            return False
        ds = build_dataset(raw, dlg.result, Path(path).stem, "added")
        if len(ds.df) < 12:
            messagebox.showwarning("Dữ liệu quá ít", "Cần ít nhất 12 dòng hợp lệ để chạy phân cụm.")
            return False
        ds.df = assign_test(ds.df, default_test_count(len(ds.df)), seed=42)
        self.datasets["added"] = ds
        self.source.set("added")
        self.refresh_views()
        return True

    def refresh_views(self):
        self.update_info()
        for key in ("overview", "analysis", "eval"):
            if key in self.views:
                self.views[key].refresh()

    def after_split_change(self):
        for key in ("analysis", "eval"):
            if key in self.views:
                self.views[key].refresh()

    def refresh_history(self):
        if "history" in self.views:
            self.views["history"].refresh()

    # ----- tab Dashboard của lần chạy -----
    def refresh_history_marks(self):
        if "history" in self.views:
            self.views["history"].mark_opened()

    def toggle_dashboard(self, sid):
        key = f"dash:{sid}"
        if key in self.host.tabs:
            self.host.remove(key)
        else:
            self.add_dashboard(sid, select=True)
        self.save_state()

    def add_dashboard(self, sid, select=False):
        try:
            meta = json.loads((HISTORY_DIR / sid / "meta.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return
        title = f"Dashboard {short(meta['dataset_name'], 14)} · {meta['created_at'][11:16]}"
        key = f"dash:{sid}"
        self.host.add(key, title, lambda parent: SessionDashboard(parent, sid), color=BLUE_TAB, sel_color=BLUE_TAB_SEL, closable=True)
        if select:
            self.host.select(key)

    def save_state(self):
        pass   # trạng thái tab Dashboard chỉ giữ trong lúc app đang mở; thoát app là xóa

    def restore_dashboards(self):
        self.refresh_history()

    def on_close(self):
        ev = self.views.get("eval")
        if ev is not None and ev.running:
            if not messagebox.askyesno("Đang chạy thuật toán", "Thuật toán đang chạy. Dừng và thoát? (lần chạy này sẽ không được lưu)"):
                return
            ev.cancel.set()
        if ev is not None:
            try:
                ev.after_cancel(ev._poll_id)
            except Exception:  # noqa: BLE001
                pass
        try:
            faulthandler.disable()
            if self._crash_fh:
                self._crash_fh.close()
        except Exception:  # noqa: BLE001
            pass
        cleanup_temp(final=True)
        self.destroy()


def main():
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    app = App()
    if app.ds is None and not app.open_added():
        app.destroy()
        return
    app.refresh_views()
    app.mainloop()


if __name__ == "__main__":
    main()
