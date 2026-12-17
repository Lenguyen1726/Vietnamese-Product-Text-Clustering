"""TV3 • Đánh giá cụm trên cùng tập ID. Xem hướng dẫn trong gói bàn giao."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.clustering_metrics import compute_clustering_metrics
from src.evaluation.experiment_comparison import (
    EXPERIMENTS,
    best_k_by_experiment,
    save_comparison,
)
from src.utils.experiment_io import load_aligned_vectors, make_default_specs

LOGGER = logging.getLogger(__name__)
KEY = ["vectorization", "algorithm", "k", "seed"]
LABEL_COLS = ["run_id", "listing_id", "split", *KEY, "cluster_id"]
DETAIL_COLS = [
    "listing_id",
    "cluster_id",
    "a_i",
    "b_i",
    "silhouette",
    "nearest_other_cluster",
    "split",
    *KEY,
    "run_id",
]


def prepare_labels(frame):
    missing = set(LABEL_COLS[1:]).difference(frame.columns)
    if missing:
        raise ValueError(f"Thiếu cột nhãn {sorted(missing)}.")
    frame = frame.copy()
    if frame[LABEL_COLS[1:]].isna().any().any():
        raise ValueError("Nhãn có giá trị thiếu.")
    for col in ["listing_id", "split", "algorithm", "vectorization"]:
        frame[col] = frame[col].astype(str).str.strip()
        if frame[col].eq("").any():
            raise ValueError(f"Cột {col} có giá trị rỗng.")
    frame["split"] = frame["split"].str.lower()
    if not frame["split"].isin(["train", "dev", "test"]).all():
        raise ValueError("Split lạ trong nhãn.")
    for col in ["k", "seed", "cluster_id"]:
        num = pd.to_numeric(frame[col], errors="raise")
        if not np.isfinite(num).all() or (num % 1 != 0).any():
            raise ValueError(f"{col} phải là số nguyên.")
        frame[col] = num.astype(int)
    if (
        (frame.k < 2).any()
        or (frame.seed < 0).any()
        or not ((frame.cluster_id >= 0) & (frame.cluster_id < frame.k)).all()
    ):
        raise ValueError("K, seed hoặc cluster_id ngoài phạm vi.")
    if "run_id" not in frame:
        frame["run_id"] = (
            frame.vectorization
            + "_"
            + frame.algorithm
            + "_k"
            + frame.k.astype(str)
            + "_seed"
            + frame.seed.astype(str)
        )
    if frame.run_id.isna().any() or frame.run_id.astype(str).str.strip().eq("").any():
        raise ValueError("run_id rỗng.")
    runs = frame[KEY + ["run_id"]].drop_duplicates()
    if runs.duplicated(KEY).any() or runs.run_id.duplicated().any():
        raise ValueError("Mỗi run_id phải ứng với duy nhất một tổ hợp, K và seed.")
    if frame.duplicated(["run_id", "listing_id"]).any():
        raise ValueError("Trùng listing_id trong một run.")
    return frame[LABEL_COLS]


def check_grid(frame):
    """The published protocol is 81 configurations, 189 runs, train and dev only."""
    expected = {
        (v, alg, k, seed)
        for v, alg in EXPERIMENTS
        for k in range(2, 11)
        for seed in ([0] if alg == "agglomerative" else [0, 1, 2])
    }
    actual = set(frame[KEY].drop_duplicates().itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(
            f"Lưới 189 lượt thiếu {len(expected - actual)}, thừa {len(actual - expected)}."
        )
    if set(frame.split) != {"train", "dev"}:
        raise ValueError("Lưới Dev chỉ nhận Train và Dev.")


def _validate_runs(frame, aligned, split, full):
    if frame.empty:
        raise ValueError(f"Không có nhãn cho {split}.")
    if not set(frame.vectorization).issubset(aligned):
        raise ValueError("Thiếu ma trận cho một biểu diễn trong nhãn.")
    for name, block in frame.groupby("vectorization"):
        X, meta = aligned[name]
        if len(meta) != X.shape[0] or meta.listing_id.duplicated().any():
            raise ValueError(f"Mapping {name} sai kích thước hoặc trùng ID.")
        split_map = meta.set_index(meta.listing_id.astype(str))["split"]
        if not block.listing_id.map(split_map).eq(block.split).all():
            raise ValueError(f"{name} có ID ngoài mapping hoặc sai split.")
        # Per-run uniqueness plus exact split sizes prove equality of the ID sets.
        sizes = block.groupby(["run_id", "split"]).size().unstack(fill_value=0)
        for part in ["train", split] if full else [split]:
            if part not in sizes or not sizes[part].eq(int(split_map.eq(part).sum())).all():
                raise ValueError(f"{name} thiếu ID thuộc {part}.")
        if full:
            found = block[block.split == "train"].groupby(["run_id", "k"]).cluster_id.nunique()
            if not found.eq(found.index.get_level_values("k")).all():
                raise ValueError("Số cụm Train thực tế khác K.")


def _evaluate(aligned, frame, split, working_memory):
    metrics, negatives = [], []
    dev = frame.loc[frame.split.eq(split)]
    lookup = {name: pd.Index(meta.listing_id.astype(str)) for name, (_, meta) in aligned.items()}
    for key, group in dev.groupby(["run_id", *KEY], sort=False):
        identity = dict(zip(["run_id", *KEY], key))
        name, algorithm = key[1:3]
        ids = group.listing_id.to_numpy()
        X = aligned[name][0][lookup[name].get_indexer(ids)]
        start = time.perf_counter()
        values, details = compute_clustering_metrics(
            X,
            group.cluster_id.to_numpy(),
            ids=ids,
            working_memory=working_memory,
            return_samples=True,
        )
        metrics.append(
            {
                **identity,
                "split": split,
                "experiment_id": EXPERIMENTS.get((name, algorithm), ""),
                **values,
                "elapsed_seconds": time.perf_counter() - start,
                "error": values["status_detail"],
            }
        )
        if not details.empty:
            neg = details.loc[details.silhouette < 0].copy()
            if len(neg):
                negatives.append(neg.assign(split=split, **identity))
    negative = (
        pd.concat(negatives, ignore_index=True)[DETAIL_COLS]
        if negatives
        else pd.DataFrame(columns=DETAIL_COLS)
    )
    return pd.DataFrame(metrics), negative


def evaluate_labels(aligned_vectors, labels_frame, split="dev", working_memory=256):
    frame = prepare_labels(labels_frame)
    _validate_runs(frame, aligned_vectors, split, False)
    return _evaluate(aligned_vectors, frame, split, working_memory)


def export_selected(frame, metrics, selection, output_dir):
    candidate = selection["global_candidate"]
    if candidate is None:
        raise ValueError("Không có cấu hình Dev hợp lệ.")
    pair = metrics.loc[
        metrics.vectorization.eq(candidate["vectorization"])
        & metrics.algorithm.eq(candidate["algorithm"])
        & metrics.k.eq(candidate["k"])
    ]
    # Use seed 0 by protocol. Never maximize over seeds for handoff.
    run = pair.sort_values("seed").iloc[0]
    labels = frame[frame.run_id.eq(run.run_id) & frame.split.isin(["train", "dev"])].copy()
    train = labels[labels.split.eq("train")]
    labels.to_csv(output_dir / "selected_cluster_labels.csv", index=False, encoding="utf-8-sig")
    if len(train):
        train.to_csv(output_dir / "selected_train_labels.csv", index=False, encoding="utf-8-sig")
    sizes = labels.groupby(["cluster_id", "split"]).size().unstack(fill_value=0)
    sizes.to_csv(output_dir / "selected_cluster_sizes.csv", encoding="utf-8-sig")
    selection.update(
        {
            "run_id": run.run_id,
            "vectorization": run.vectorization,
            "algorithm": run.algorithm,
            "k": int(run.k),
            "seed": int(run.seed),
            "fit_split": "train" if len(train) else None,
            "evaluation_metric": "cosine",
            "normalization": "L2 per row",
            "selection_seeds": sorted(pair.seed.astype(int).tolist()),
            "selection_k_values": sorted(metrics.k.unique().tolist()),
            "n_configurations": len(metrics[KEY[:3]].drop_duplicates()),
            "n_evaluation_runs": len(metrics),
            "cluster_ids": sorted(labels.cluster_id.unique().tolist()),
            "labels_file": "selected_cluster_labels.csv",
            "train_labels_file": "selected_train_labels.csv" if len(train) else None,
            "n_train": len(train),
            "n_dev": len(labels) - len(train),
            "selected_run_dev": {
                c: float(run[c])
                for c in (
                    "compactness_cosine",
                    "separation_cosine",
                    "silhouette_cosine",
                    "negative_silhouette_rate",
                )
            },
            "n_negative_dev": int(run.n_negative_silhouette),
            "test_used_for_selection": False,
            "assignment_rule": {
                "kmeans": "nearest train centroid by Euclidean distance",
                "agglomerative": "minimum mean cosine distance to train members",
                "kmedoids": "nearest train medoid by cosine distance",
            }.get(run.algorithm),
        }
    )
    (output_dir / "selected_configuration.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    LOGGER.info("Selected %s on Dev", run.run_id)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate cluster labels using cosine Compactness, Separation and Silhouette."
    )
    parser.add_argument("--tfidf-matrix", default="artifacts/vectors/X_tfidf.npz")
    parser.add_argument("--tfidf-mapping", default="artifacts/vectors/vector_index.csv")
    parser.add_argument("--word2vec-matrix", default="artifacts/vectors/X_word2vec.npy")
    parser.add_argument("--word2vec-mapping", default="artifacts/vectors/word2vec_mapping.csv")
    parser.add_argument("--phobert-matrix", default="artifacts/vectors/X_phobert.npy")
    parser.add_argument("--phobert-mapping", default="artifacts/vectors/phobert_mapping.csv")
    parser.add_argument("--splits", default="data/processed/splits.csv")
    parser.add_argument("--labels-file", default="artifacts/clustering/clustering_labels_all.csv")
    parser.add_argument("--output-dir", default="artifacts/evaluation")
    parser.add_argument("--vectorizations", default="tfidf,word2vec,phobert")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument(
        "--dev-comparison",
        default=None,
        help="Required for test: experiment_comparison.csv produced from Dev.",
    )
    parser.add_argument("--working-memory", type=int, default=256)
    parser.add_argument("--no-common-only", action="store_true")
    parser.add_argument(
        "--require-full-grid",
        action="store_true",
        help="Check 189 runs and full Train/Dev coverage.",
    )
    parser.add_argument("--run-log", type=Path, help="Optional clustering_run_log.csv for timings.")
    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = build_arg_parser().parse_args()
    if args.split == "test" and not (args.allow_test and args.dev_comparison):
        raise PermissionError("Test cần --allow-test và --dev-comparison sau khi khóa cấu hình.")
    if args.require_full_grid and (args.no_common_only or args.split != "dev"):
        raise ValueError("Lưới đầy đủ chỉ so sánh trên danh sách ID Dev chung.")
    specs = make_default_specs(
        args.tfidf_matrix,
        args.tfidf_mapping,
        args.word2vec_matrix,
        args.word2vec_mapping,
        args.phobert_matrix,
        args.phobert_mapping,
    )
    names = [item.strip() for item in args.vectorizations.split(",") if item.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError("Danh sách vectorization trống hoặc trùng.")
    aligned, coverage, _ = load_aligned_vectors(
        specs,
        Path(args.splits),
        vectorizations=names,
        common_only=not args.no_common_only,
    )
    if args.require_full_grid:
        for name in names:
            source = pd.read_csv(specs[name].mapping_path, dtype=str, keep_default_na=False)
            if "row_index" in source and not np.array_equal(
                pd.to_numeric(source.row_index).to_numpy(), np.arange(len(source))
            ):
                raise ValueError(f"Cần sắp mapping {name} theo row_index trước khi chạy.")
            if name == "phobert" and (
                "text_column" not in source or not source.text_column.eq("clean_text").all()
            ):
                raise ValueError("Cần đúng cặp vector và mapping PhoBERT dùng clean_text.")
            if "has_vector" in source:
                declared = source.has_vector.str.lower().isin(["true", "1", "yes"])
                if source.loc[~declared, "listing_id"].isin(aligned[name][1].listing_id).any():
                    raise ValueError(
                        f"{name} có ID được đánh dấu thiếu vector trong danh sách chung."
                    )
    frame = prepare_labels(
        pd.read_csv(args.labels_file, dtype={"listing_id": str}, keep_default_na=False)
    )
    if args.require_full_grid:
        check_grid(frame)
    frame = frame.loc[frame.vectorization.isin(names)].copy()
    if args.split == "test":
        dev_best = best_k_by_experiment(pd.read_csv(args.dev_comparison))
        if dev_best.empty:
            raise ValueError("Thiếu cấu hình đã chọn trên Dev.")
        frame = frame.loc[frame.seed.eq(0)].merge(
            dev_best[KEY[:3]],
            on=KEY[:3],
            how="inner",
            validate="many_to_one",
        )
    _validate_runs(frame, aligned, args.split, args.require_full_grid)
    metrics, negative = _evaluate(aligned, frame, args.split, args.working_memory)
    if args.run_log:
        log = pd.read_csv(args.run_log)
        if args.require_full_grid and (len(log) != 189 or not log.status.eq("ok").all()):
            raise ValueError("Cần đủ 189 lượt phân cụm thành công trong log.")
        times = log.loc[log.status.eq("ok"), ["run_id", *KEY, "elapsed_seconds"]]
        metrics = metrics.merge(
            times.rename(columns={"elapsed_seconds": "clustering_seconds"}),
            on=["run_id", *KEY],
            how="left",
            validate="one_to_one",
        )
        if metrics.clustering_seconds.isna().any():
            raise ValueError("Không khớp nhãn với log phân cụm.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.split == "dev" else "_test"
    for name, data in [
        ("clustering_metrics", metrics),
        ("negative_silhouette_cases", negative),
        ("evaluation_vector_coverage", coverage),
    ]:
        data.to_csv(output_dir / f"{name}{suffix}.csv", index=False, encoding="utf-8-sig")
    if args.split == "dev":
        comparison, selection = save_comparison(output_dir / "clustering_metrics.csv", output_dir)
        if args.require_full_grid and (
            len(comparison) != 81 or len(selection["per_experiment_best"]) != 9
        ):
            raise ValueError("Thiếu tổ hợp hợp lệ. Xem trạng thái trong clustering_metrics.csv.")
        export_selected(frame, metrics, selection, output_dir)
    LOGGER.info(
        "%s | %d runs | %d negative silhouettes | %s",
        args.split,
        len(metrics),
        len(negative),
        output_dir,
    )


if __name__ == "__main__":
    main()
