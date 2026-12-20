"""Điều phối 3 phương pháp Vectorization (TF-IDF, Word2Vec, PhoBERT) và kiểm tra đồng bộ.

Chỉ import và gọi hàm trong src/, không viết lại thuật toán.
    python scripts/run_vectorization.py                      # chạy cả 3 phương pháp
    python scripts/run_vectorization.py --methods tfidf      # chỉ chạy lại TF-IDF
    python scripts/run_vectorization.py --methods none       # chỉ kiểm tra các artifacts có sẵn
Phương pháp không nằm trong --methods vẫn được kiểm tra nếu file ma trận đã tồn tại.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.data.split import check_split_ratio, summarize_splits
from src.data.validate import check_dataset_consistency, check_vector_alignment, raise_if_failed
from src.utils.io import read_csv, save_csv
from src.vectorization.tfidf import (add_validity_columns, make_tfidf,
                                     vocab_coverage_with_word2vec)

ALL_METHODS = ["tfidf", "word2vec", "phobert"]
W2V_MATRIX = config.VECTOR_DIR / "X_word2vec.npy"
W2V_MAPPING = config.VECTOR_DIR / "word2vec_mapping.csv"
W2V_MODEL = config.VECTORIZER_DIR / "word2vec_skipgram.joblib"
PHOBERT_MATRIX = config.VECTOR_DIR / "X_phobert.npy"
PHOBERT_MAPPING = config.VECTOR_DIR / "phobert_mapping.csv"
CHECKS_CSV = config.VECTOR_DIR / "vectorization_checks.csv"
MANIFEST_JSON = config.VECTOR_DIR / "vectorization_manifest.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", default="all",
                        help="các phương pháp cần chạy lại, cách nhau bằng dấu phẩy: tfidf,word2vec,phobert | all | none")
    parser.add_argument("--strict", action="store_true", help="báo lỗi nếu thiếu ma trận của bất kỳ phương pháp nào")
    parser.add_argument("--phobert-model", default=None, help="tên model Hugging Face (mặc định theo phobert_encoder.py)")
    parser.add_argument("--phobert-batch-size", type=int, default=32)
    parser.add_argument("--phobert-device", default=None, help="cpu, cuda, cuda:0; mặc định tự chọn")
    parser.add_argument("--no-progress", action="store_true", help="tắt thanh tiến trình của PhoBERT")
    args = parser.parse_args()
    if args.methods == "all":
        args.run = list(ALL_METHODS)
    elif args.methods == "none":
        args.run = []
    else:
        args.run = [m.strip() for m in args.methods.split(",") if m.strip()]
        unknown = sorted(set(args.run) - set(ALL_METHODS))
        if unknown:
            parser.error(f"phương pháp không hợp lệ: {unknown}")
    return args


def gensim_available():
    """gensim chưa có bản cài sẵn cho Python 3.13+ (pip phải biên dịch, cần Visual C++). Thiếu thì bỏ qua Word2Vec."""
    try:
        import gensim  # noqa: F401
        from gensim.models import Word2Vec  # noqa: F401
        return True
    except Exception as exc:  # ImportError, hoặc gensim cũ hỏng khi import với scipy mới
        print(f"CẢNH BÁO: không dùng được gensim ({type(exc).__name__}: {exc}).")
        print(f"          Python đang chạy script: {sys.executable} (phiên bản {sys.version.split()[0]})")
        print("          Nếu đã cài gensim trong .venv, hãy kích hoạt .venv rồi chạy lại: .venv\\Scripts\\activate")
        return False


def run_word2vec():
    """Gọi các hàm có sẵn trong word2vec.py (module của TV2), không sửa thuật toán."""
    from src.vectorization import word2vec as w2v
    df = w2v.load_data()
    model = w2v.train_word2vec(df.loc[df["split"] == "train", "token_list"].tolist())
    X, mapping = w2v.vectorize_documents(df, model)
    oov_stats = w2v.compute_oov_stats(mapping)
    print(oov_stats.to_string(index=False))
    w2v.sanity_check_vietnamese(model, df)
    w2v.save_artifacts(model, X, mapping, oov_stats)


def run_phobert(args):
    """Gọi PhoBERTEncoder trong phobert_encoder.py (module của TV3), không sửa thuật toán."""
    from src.vectorization.phobert_encoder import DEFAULT_MODEL_ID, EncoderConfig, PhoBERTEncoder
    encoder = PhoBERTEncoder(EncoderConfig(model_name=args.phobert_model or DEFAULT_MODEL_ID,
                                           batch_size=args.phobert_batch_size,
                                           device=args.phobert_device,
                                           show_progress_bar=not args.no_progress))
    # clean_text chưa tách từ -> encoder tự tách bằng PyVi (đúng quy ước TV3_INTERFACE_CONTRACT mục 2.1)
    encoder.encode_csv(config.CLEAN_CSV, config.VECTOR_DIR, splits_csv=config.SPLITS_CSV)


def load_existing(df, validity_notes):
    """Nạp mọi ma trận đang có, kiểm tra thẳng hàng với dataset. Trả về (ma trận, mapping, bảng kiểm tra, validity)."""
    matrices, reports, validity = {}, [], {}

    if config.X_TFIDF.exists() and config.VECTOR_INDEX.exists():
        X, mapping = sparse.load_npz(config.X_TFIDF), read_csv(config.VECTOR_INDEX)
        matrices["tfidf"] = (X, mapping)
        reports.append(check_vector_alignment("tfidf", X, mapping, df))

    if W2V_MATRIX.exists() and W2V_MAPPING.exists():
        X, mapping = np.load(W2V_MATRIX), read_csv(W2V_MAPPING)
        matrices["word2vec"] = (X, mapping)
        reports.append(check_vector_alignment("word2vec", X, mapping, df))
        validity["word2vec"] = mapping["has_vector"].astype(bool).values if len(mapping) == len(df) else None

    if PHOBERT_MATRIX.exists() and PHOBERT_MAPPING.exists():
        X, mapping = np.load(PHOBERT_MATRIX), read_csv(PHOBERT_MAPPING)
        matrices["phobert"] = (X, mapping)
        reports.append(check_vector_alignment("phobert", X, mapping, df))
        validity["phobert"] = mapping["is_valid"].astype(bool).values if len(mapping) == len(df) else None

    for name in ALL_METHODS:
        if name not in matrices:
            validity_notes.append(f"Chưa có ma trận {name}")
    return matrices, reports, validity


def cross_checks(matrices, report_rows):
    """Kiểm tra TF-IDF tương thích với Word2Vec và PhoBERT."""
    def add(check, passed, detail=""):
        report_rows.append({"check": check, "passed": bool(passed), "detail": str(detail)})

    ids = {name: tuple(m["listing_id"].astype(str)) for name, (_, m) in matrices.items()}
    if "tfidf" in matrices:
        for other in ("word2vec", "phobert"):
            if other in matrices:
                add(f"tfidf và {other} cùng listing_id, cùng thứ tự", ids["tfidf"] == ids[other])
                add(f"tfidf và {other} cùng số dòng", matrices["tfidf"][0].shape[0] == matrices[other][0].shape[0],
                    f"{matrices['tfidf'][0].shape[0]} vs {matrices[other][0].shape[0]}")
    if "word2vec" in matrices:
        add("word2vec có chiều (n, 100)", matrices["word2vec"][0].shape[1] == 100, matrices["word2vec"][0].shape)
    if "phobert" in matrices:
        add("phobert có chiều (n, 768)", matrices["phobert"][0].shape[1] == 768, matrices["phobert"][0].shape)
    if "tfidf" in matrices and "word2vec" in matrices and config.VECTORIZER.exists() and W2V_MODEL.exists():
        try:
            cov = vocab_coverage_with_word2vec(joblib.load(config.VECTORIZER), joblib.load(W2V_MODEL))
            add("từ vựng TF-IDF phủ >= 90% trong từ vựng Word2Vec (cùng cột tokens)", cov["coverage"] >= 0.9, cov)
        except Exception as exc:  # thiếu/hỏng gensim thì không mở được model Word2Vec
            add("từ vựng TF-IDF so với Word2Vec", False, f"không kiểm chứng được model Word2Vec: {type(exc).__name__}")


def main():
    args = parse_args()
    df, splits = read_csv(config.CLEAN_CSV), read_csv(config.SPLITS_CSV)
    df["tokens"] = df["tokens"].fillna("")

    print("== 1. Kiểm tra Dataset ==")
    dataset_report = check_dataset_consistency(df, splits)
    print(dataset_report.to_string(index=False))
    raise_if_failed(dataset_report, "Kiểm tra Dataset")
    check_split_ratio(splits)
    print(summarize_splits(splits).to_string())
    df["split"] = splits["split"].values  # df và splits đã được xác nhận cùng thứ tự

    print("\n== 2. Chạy Vectorization:", ", ".join(args.run) or "(không chạy lại)", "==")
    tfidf_index = None
    if "tfidf" in args.run:
        _, _, tfidf_index = make_tfidf(df, splits)
    if "word2vec" in args.run:
        if gensim_available():
            run_word2vec()
        elif args.strict:
            raise RuntimeError("--strict: yêu cầu chạy lại Word2Vec nhưng Gensim không khả dụng.")
        elif W2V_MATRIX.exists() and W2V_MAPPING.exists():
            print("-> Bỏ qua huấn luyện Word2Vec, dùng ma trận Word2Vec có sẵn trong artifacts/vectors/ (vẫn được kiểm tra bên dưới).")
        else:
            print("-> Bỏ qua Word2Vec: chưa có gensim và chưa có X_word2vec.npy. Hãy lấy file từ TV2 hoặc dùng Python 3.12.")
    if "phobert" in args.run:
        try:
            run_phobert(args)
        except (ImportError, ModuleNotFoundError) as exc:
            if args.strict:
                raise
            print(f"CẢNH BÁO: không chạy được PhoBERT vì thiếu thư viện ({exc}). Bỏ qua bước này.")

    print("\n== 3. Kiểm tra thứ tự dòng và listing_id của các ma trận ==")
    notes = []
    matrices, reports, validity = load_existing(df, notes)
    rows = list(dataset_report.to_dict("records"))
    for rep in reports:
        rows.extend(rep.to_dict("records"))
    cross_checks(matrices, rows)
    checks = pd.DataFrame(rows)
    print(checks[checks["check"].str.startswith(("[", "tfidf", "word2vec", "phobert", "từ vựng"))].to_string(index=False))
    for note in notes:
        print("CẢNH BÁO:", note)
    save_csv(checks, CHECKS_CSV)
    if args.strict and notes:
        sys.exit("--strict: thiếu ma trận " + "; ".join(notes))
    raise_if_failed(checks, "Kiểm tra Vectorization")

    print("\n== 4. Ghi vector_index.csv thống nhất ==")
    if "tfidf" not in matrices:
        sys.exit("Chưa có ma trận TF-IDF, hãy chạy với --methods tfidf.")
    index = tfidf_index if tfidf_index is not None else matrices["tfidf"][1]
    index = index[[c for c in index.columns if not c.startswith("valid_")]]
    index = add_validity_columns(index, validity)
    save_csv(index, config.VECTOR_INDEX)
    print(f"{config.VECTOR_INDEX.relative_to(config.ROOT)}: {len(index)} dòng | cột: {', '.join(index.columns)}")

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_rows": int(len(index)),
        "seed": config.SEED,
        "row_order": "giống listings_clean.csv và splits.csv; khóa đối chiếu là listing_id",
        "matrices": {name: {"shape": list(X.shape), "sparse": bool(sparse.issparse(X)),
                            "n_valid": int(m["is_valid"].sum()) if "is_valid" in m.columns
                            else int(m["has_vector"].sum()) if "has_vector" in m.columns else None}
                     for name, (X, m) in matrices.items()},
        "missing": notes,
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Xong. Báo cáo kiểm tra:", CHECKS_CSV.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
