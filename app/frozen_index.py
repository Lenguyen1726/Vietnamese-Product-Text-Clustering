"""Presentation adapter: read saved Train labels and reuse the group's retrieval API."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src.retrieval.search import (
    DROP_SAME_TITLE,
    DUP_JACCARD,
    RetrievalIndex,
    _norm_title,
)

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "artifacts/evaluation_core_retest"
TOPICS = ROOT / "artifacts/topics_core_retest"


class FrozenTrainIndex(RetrievalIndex):
    """Prepare the existing search engine from exported data, without fitting K-Means."""

    def __init__(self, evaluation_dir=EVALUATION):
        evaluation_dir = Path(evaluation_dir)
        config = json.loads((evaluation_dir / "selected_configuration.json").read_text(encoding="utf-8"))
        if (config["vectorization"], config["algorithm"], config["fit_split"],
                config["selection_split"], config["evaluation_metric"]) != (
                    "word2vec", "kmeans", "train", "dev", "cosine"):
            raise ValueError("Cấu hình không tương thích với Retrieval Word2Vec/K-Means hiện có.")
        if config["test_used_for_selection"]:
            raise ValueError("Cấu hình đã dùng Test để chọn.")
        self.k, self.seed = int(config["k"]), int(config["seed"])
        self.run_id, self.vectorization, self.algorithm = (
            config["run_id"], config["vectorization"], config["algorithm"])
        self.dup_jaccard, self.drop_same_title = DUP_JACCARD, DROP_SAME_TITLE
        self._w2v = None
        mapping = pd.read_csv(ROOT / "artifacts/vectors/word2vec_mapping.csv", dtype={"listing_id": str})
        split = pd.read_csv(ROOT / "data/processed/splits.csv", dtype={"listing_id": str}).set_index("listing_id")["split"]
        labels = pd.read_csv(evaluation_dir / config["train_labels_file"], dtype={"listing_id": str})
        if (not labels.split.eq("train").all() or not labels.run_id.eq(self.run_id).all()
                or labels.listing_id.duplicated().any() or mapping.listing_id.duplicated().any()
                or not np.array_equal(mapping.row_index.to_numpy(), np.arange(len(mapping)))):
            raise ValueError("Mapping hoặc nhãn Train không đúng phiên bản.")
        split_for_mapping = split.reindex(mapping.listing_id)
        if split_for_mapping.isna().any():
            raise ValueError("Thiếu thông tin split.")
        train = mapping.loc[split_for_mapping.eq("train").to_numpy()].copy()
        train = train[train.listing_id.isin(labels.listing_id)]
        if set(train.listing_id) != set(labels.listing_id) or len(train) != config["n_train"]:
            raise ValueError("Vector và nhãn Train không khớp.")
        matrix = np.load(ROOT / "artifacts/vectors/X_word2vec.npy", mmap_mode="r", allow_pickle=False)
        if matrix.ndim != 2 or matrix.shape[0] != len(mapping):
            raise ValueError("Kích thước vector và mapping không khớp.")
        X = matrix[train.row_index.to_numpy()]
        if not np.isfinite(X).all() or (np.linalg.norm(X, axis=1) == 0).any():
            raise ValueError("Vector Train không hợp lệ.")
        self.ids = train.listing_id.to_numpy()
        self.id_to_idx = {lid: j for j, lid in enumerate(self.ids)}
        info = pd.read_csv(ROOT / "data/processed/listings_clean.csv", dtype={"listing_id": str}).set_index("listing_id")
        self.info = info.loc[self.ids].fillna("")
        self.names = self.info.product_name.astype(str).to_numpy()
        self.groups = self.info.category_group.astype(str).to_numpy()
        self.urls = self.info.url.astype(str).to_numpy()
        self.titles = np.array([_norm_title(t) for t in self.names], dtype=object)
        self.token_sets = [frozenset(str(t).split()) for t in self.info.tokens]
        self.Xn = normalize(X, norm="l2", axis=1).astype(np.float32)
        self.labels = labels.set_index("listing_id").loc[self.ids, "cluster_id"].to_numpy(dtype=int)
        if set(self.labels) != set(range(self.k)):
            raise ValueError("Thiếu nhãn cụm đã lưu.")
        self.valid = np.ones(len(self.ids), dtype=bool)
        self.catalog_mask = self.valid.copy()
        self.train_mask = self.valid.copy()
        self.splits = np.full(len(self.ids), "train")
        # Same centroid construction as the existing RetrievalIndex. No training.
        self.centroids = np.vstack([self.Xn[self.labels == c].mean(axis=0) for c in range(self.k)])
