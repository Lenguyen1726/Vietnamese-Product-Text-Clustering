"""Rebuild read-only app tables from the team's existing exports. No fitting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.dev_details import analyse
from src.topics.title_captions import build_title_captions
from src.utils.experiment_io import load_aligned_vectors, make_default_specs

ART = ROOT / "artifacts"
DATA = ROOT / "data/processed"
EVAL = ART / "evaluation_core_retest"
OUTPUT = ART / "app_dev"


def _vectors():
    v = ART / "vectors"
    specs = make_default_specs(
        v / "X_tfidf.npz",
        v / "vector_index.csv",
        v / "X_word2vec.npy",
        v / "word2vec_mapping.csv",
        v / "X_phobert.npy",
        v / "phobert_mapping.csv",
    )
    aligned, _, _ = load_aligned_vectors(specs, DATA / "splits.csv", common_only=True)
    return aligned


def build(output=OUTPUT):
    listings = pd.read_csv(DATA / "listings_clean.csv", dtype={"listing_id": str}).set_index(
        "listing_id", verify_integrity=True
    )
    source = pd.read_csv(ART / "clustering_core_retest/clustering_labels_all.csv")
    labels = source[source.seed.eq(0) & source.split.isin(["train", "dev"])].copy()
    runs = pd.read_csv(EVAL / "clustering_metrics.csv")
    metrics = runs[runs.seed.eq(0) & runs.split.eq("dev")]
    original = pd.read_csv(EVAL / "selected_train_labels.csv")
    train = labels[labels.run_id.isin(original.run_id) & labels.split.eq("train")]
    cols = ["listing_id", "cluster_id", "run_id", "split"]
    pd.testing.assert_frame_equal(
        train[cols].sort_values("listing_id").reset_index(drop=True),
        original[cols].sort_values("listing_id").reset_index(drop=True),
    )
    split = pd.read_csv(DATA / "splits.csv").set_index("listing_id", verify_integrity=True)
    if not split.loc[train.listing_id, "split"].eq("train").all():
        raise ValueError("Mã bài ngoài Train.")
    captions = build_title_captions(
        train.join(listings[["product_name", "clean_text"]], on="listing_id")
    )
    captions["run_id"] = original.run_id.iloc[0]
    print(captions.to_string(index=False), flush=True)
    points, keywords = analyse(labels, metrics, listings, _vectors())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        for filename, data in [
            ("captions_title.csv", captions),
            ("dev_points.csv", points),
            ("train_keywords.csv", keywords),
        ]:
            data.to_csv(
                Path(temp) / filename, index=False, encoding="utf-8-sig", lineterminator="\n"
            )
        for path in Path(temp).iterdir():
            path.replace(output / path.name)
    print(f"{len(points)} dòng Dev, {points.run_id.nunique()} cấu hình tại seed 0.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    build(parser.parse_args().output_dir)
