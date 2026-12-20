"""Orchestrator script for TV4 Topic Modeling.

Outputs saved to artifacts/topics/:
  - keywords.csv
  - captions.csv (gồm cả `caption` từ c-TF-IDF và `caption_llm` nếu bật --use-llm)
  - representatives.csv
  - wordclouds/cluster_<id>_wordcloud.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.topics.caption import add_llm_captions, generate_captions
from src.topics.keywords import extract_keywords
from src.topics.representatives import select_representatives
from src.topics.wordcloud import generate_wordclouds
from src.utils.experiment_io import load_aligned_vectors, make_default_specs


def _find_vietnamese_font() -> str | None:
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def main():
    parser = argparse.ArgumentParser(description="Generate Topic Modeling artifacts.")
    parser.add_argument("--config", default="artifacts/evaluation/selected_configuration.json")
    parser.add_argument("--labels-file", default=None, help="Override path to *_labels.csv")
    parser.add_argument("--listings", default="data/processed/listings_clean.csv")
    parser.add_argument("--splits", default="data/processed/splits.csv")
    parser.add_argument("--vectorization", default=None)
    parser.add_argument("--algorithm", default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="artifacts/topics")
    parser.add_argument("--top-keywords", type=int, default=15)
    parser.add_argument("--top-reps", type=int, default=3)
    parser.add_argument("--use-llm", action="store_true", help="Bật sinh thêm caption_llm bằng Gemini")
    parser.add_argument("--font-path", default=None)
    args = parser.parse_args()

    # 1. Đọc cấu hình được chọn (nếu không truyền tay)
    vectorization, algorithm, k = args.vectorization, args.algorithm, args.k
    config_path = Path(args.config)
    if (vectorization is None or algorithm is None or k is None) and config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8")).get("global_candidate") or {}
        vectorization = vectorization or cfg.get("vectorization")
        algorithm = algorithm or cfg.get("algorithm")
        k = k if k is not None else cfg.get("k")

    if not vectorization or not algorithm or k is None:
        raise ValueError(
            "Thiếu vectorization/algorithm/k. Hãy truyền qua CLI hoặc đảm bảo có selected_configuration.json."
        )

    # 2. Xác định file labels
    labels_path = Path(args.labels_file) if args.labels_file else (
        config_path.parent / "selected_train_labels.csv"
    )
    if not labels_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file labels: {labels_path}")

    labels_df = pd.read_csv(labels_path, dtype={"listing_id": str})
    mask = (
        (labels_df["split"].str.lower() == "train")
        & (labels_df["vectorization"] == vectorization)
        & (labels_df["algorithm"] == algorithm)
        & (labels_df["k"].astype(int) == int(k))
        & (labels_df["seed"].astype(int) == int(args.seed))
    )
    subset = labels_df.loc[mask, ["listing_id", "cluster_id"]].copy()
    if subset.listing_id.duplicated().any():
        raise ValueError("Trùng listing_id trong nhãn Train.")
    if subset.empty:
        raise ValueError(
            f"Không tìm thấy dữ liệu train cho {vectorization}/{algorithm}/k={k}/seed={args.seed} "
            f"trong {labels_path}"
        )

    # 3. Ghép văn bản gốc (clean_text) và vector tương ứng theo listing_id
    listings = pd.read_csv(args.listings, dtype={"listing_id": str})
    specs = make_default_specs(
        "artifacts/vectors/X_tfidf.npz", "artifacts/vectors/vector_index.csv",
        "artifacts/vectors/X_word2vec.npy", "artifacts/vectors/word2vec_mapping.csv",
        "artifacts/vectors/X_phobert.npy", "artifacts/vectors/phobert_mapping.csv",
    )
    aligned, _, _ = load_aligned_vectors(
        specs, Path(args.splits), vectorizations=[vectorization], common_only=False
    )
    X_all, meta = aligned[vectorization]

    merged = meta.loc[meta.split.eq("train"), ["listing_id", "row_index_aligned"]].merge(subset, on="listing_id", how="inner", validate="one_to_one")
    if len(merged) != len(subset):
        raise ValueError("Nhãn Train không khớp mapping vector.")
    merged = merged.merge(
        listings[["listing_id", "clean_text"]], on="listing_id", how="left", validate="one_to_one"
    )
    if merged.clean_text.isna().any():
        raise ValueError("Thiếu văn bản tương ứng với nhãn Train.")
    texts = merged["clean_text"].astype(str).tolist()
    cluster_labels = merged["cluster_id"].astype(int).tolist()
    listing_ids = merged["listing_id"].astype(str).tolist()
    X_train = X_all[merged["row_index_aligned"].to_numpy()]

    # 4. Chạy 4 module Topic Modeling
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    keywords_df = extract_keywords(texts, cluster_labels, top_n=args.top_keywords)
    representatives_df = select_representatives(
        X_train, texts, cluster_labels, listing_ids, top_n=args.top_reps
    )
    captions_df = generate_captions(texts, cluster_labels, keywords_df)

    if args.use_llm:
        captions_df = add_llm_captions(captions_df, keywords_df, representatives_df)

    font_path = args.font_path or _find_vietnamese_font()
    clouds = generate_wordclouds(keywords_df, output_dir=out_dir / "wordclouds", font_path=font_path)
    if set(clouds) != set(cluster_labels):
        raise ValueError("Có cụm không có từ khóa hợp lệ để tạo WordCloud.")

    # 5. Lưu kết quả
    keywords_df.to_csv(out_dir / "keywords.csv", index=False, encoding="utf-8-sig")
    captions_df.to_csv(out_dir / "captions.csv", index=False, encoding="utf-8-sig")
    representatives_df.to_csv(out_dir / "representatives.csv", index=False, encoding="utf-8-sig")

    print(f"[DONE] Đã xuất kết quả Topic Modeling vào: {out_dir}")
    print(captions_df.to_string(index=False))


if __name__ == "__main__":
    main()
