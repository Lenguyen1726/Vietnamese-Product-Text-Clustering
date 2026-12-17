"""Regression tests for TV3 evaluation. Uses synthetic data only."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.metrics import silhouette_samples

from scripts import evaluate
from src.evaluation.clustering_metrics import compute_clustering_metrics
from src.evaluation.experiment_comparison import (
    EXPERIMENTS,
    aggregate_experiment_results,
    best_k_by_experiment,
    select_candidate_configuration,
)


@pytest.mark.parametrize("as_sparse", [False, True])
def test_against_sklearn_across_chunks(as_sparse):
    rng = np.random.default_rng(20)
    x = rng.normal(size=(541, 13))
    x = sparse.csr_matrix(x) if as_sparse else x
    y = np.arange(x.shape[0]) % 7
    result, details = compute_clustering_metrics(x, y, working_memory=1, return_samples=True)
    ref = silhouette_samples(x, y, metric="cosine")
    np.testing.assert_allclose(details.silhouette, ref, atol=1e-12)
    assert result["n_negative_silhouette"] == int((ref < 0).sum())


def test_singleton_and_hand_computed_cosine():
    # Same directions at different scales, plus one singleton in the opposite direction.
    x = np.array([[2, 0], [1, 0], [0, 1], [0, 3], [-1, 0]])
    m, detail = compute_clustering_metrics(x, [1, 1, 5, 5, 8], return_samples=True)
    assert m["n_singleton_clusters"] == 1
    assert m["compactness_cosine"] == 0 and m["separation_cosine"] == 1
    assert m["silhouette_cosine"] == pytest.approx(0.8)
    assert np.isnan(detail.a_i.iloc[-1]) and detail.silhouette.iloc[-1] == 0
    assert detail.nearest_other_cluster.iloc[0] == 5


def test_cluster_means_instead_of_nearest_point():
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [0.6, 0.8]])
    m, d = compute_clustering_metrics(x, [0, 0, 1, 1, 2], return_samples=True)
    assert d.nearest_other_cluster[0] == 2
    assert d.b_i[0] == pytest.approx(0.4)
    assert d.silhouette[0] == pytest.approx(-0.6)
    assert m["compactness_cosine"] == pytest.approx(1.5)


def test_identical_points_have_zero_silhouette():
    assert compute_clustering_metrics(np.ones((4, 1)), [0, 0, 1, 1])["silhouette_cosine"] == 0


@pytest.mark.parametrize("y", [[0, 0, 0], [1, 2, 3]])
def test_invalid_partition_logged(y):
    result = compute_clustering_metrics(np.eye(3), y)
    assert result["status"] == "invalid" and np.isnan(result["silhouette_cosine"])


@pytest.mark.parametrize("value", [0, np.nan, np.inf])
def test_invalid_vector_rejected(value):
    with pytest.raises(ValueError):
        compute_clustering_metrics(np.diag([1.0, 1.0, value]), [0, 0, 1])


def test_selection_dev_only_keeps_one_row_and_ignores_failed_seed():
    df = pd.DataFrame(
        [
            ["test", 7, 0, 0.99, "ok"],
            ["dev", 2, 0, 0.8, "ok"],
            ["dev", 2, 1, 0.7, "failed"],
            ["dev", 3, 0, 0.5, "ok"],
            ["dev", 4, 0, 0.6, "ok"],
            ["dev", 4, 1, 0.4, "ok"],
        ],
        columns=["split", "k", "seed", "silhouette_cosine", "status"],
    )
    df = df.assign(algorithm="kmeans", vectorization="tfidf")
    c = aggregate_experiment_results(df)
    best = best_k_by_experiment(c).iloc[0]
    assert best.k == 3 and np.isnan(best.silhouette_cosine_std)
    assert select_candidate_configuration(c[c.split == "test"])["global_candidate"] is None
    with pytest.raises(ValueError):
        aggregate_experiment_results(pd.concat([df, df]))


def fixture_labels():
    meta = pd.DataFrame(
        {
            "listing_id": ["000", "001", "002", "003", "004", "005", "006"],
            "split": ["train"] * 2 + ["dev"] * 4 + ["test"],
        }
    )
    x = np.array([[0, 1], [1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [1, 1]])
    labels = meta.iloc[:6].assign(
        algorithm="kmeans", vectorization="word2vec", k=2, seed=0, cluster_id=[1, 0, 0, 0, 1, 1]
    )
    return {"word2vec": (x, meta)}, labels


def test_dev_only_and_alignment_by_id():
    aligned, labels = fixture_labels()
    m, neg = evaluate.evaluate_labels(aligned, labels.iloc[::-1])
    assert m.n_samples.item() == 4 and m.silhouette_cosine.item() == 1 and neg.empty


@pytest.mark.parametrize(
    "error", ["missing", "duplicate", "wrong_split", "invalid_label", "fraction"]
)
def test_bad_labels_do_not_silently_change_population(error):
    aligned, labels = fixture_labels()
    if error == "missing":
        labels = labels.iloc[:-1]
    elif error == "duplicate":
        labels = pd.concat([labels, labels.iloc[-1:]])
    elif error == "wrong_split":
        labels.loc[5, "listing_id"] = "006"
    elif error == "invalid_label":
        labels.loc[5, "cluster_id"] = 2
    else:
        labels["cluster_id"] = 0.5
    with pytest.raises(ValueError):
        evaluate.evaluate_labels(aligned, labels)


def test_official_grid():
    labels = pd.DataFrame(
        [
            (v, a, k, seed, split)
            for v, a in EXPERIMENTS
            for k in range(2, 11)
            for seed in ([0] if a == "agglomerative" else [0, 1, 2])
            for split in ["train", "dev"]
        ],
        columns=evaluate.KEY + ["split"],
    )
    evaluate.check_grid(labels)
    with pytest.raises(ValueError):
        evaluate.check_grid(labels.iloc[2:])
    with pytest.raises(ValueError):
        evaluate.check_grid(labels.assign(split="test"))


def test_test_is_locked(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate", "--split", "test"])
    with pytest.raises(PermissionError):
        evaluate.main()


def test_cli_selected_labels_and_leading_zeros(tmp_path, monkeypatch):
    aligned, labels = fixture_labels()
    x, meta = aligned["word2vec"]
    np.save(tmp_path / "X.npy", x)
    meta.assign(row_index=range(len(meta))).to_csv(tmp_path / "map.csv", index=False)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--labels-file",
            str(tmp_path / "labels.csv"),
            "--output-dir",
            str(tmp_path),
            "--splits",
            str(tmp_path / "map.csv"),
            "--vectorizations",
            "word2vec",
            "--word2vec-matrix",
            str(tmp_path / "X.npy"),
            "--word2vec-mapping",
            str(tmp_path / "map.csv"),
        ],
    )
    evaluate.main()
    config = json.loads((tmp_path / "selected_configuration.json").read_text(encoding="utf-8"))
    assert config["seed"] == 0 and config["n_train"] == 2 and config["n_dev"] == 4
    assert config["global_candidate"]["silhouette_cosine_std"] is None
    t = pd.read_csv(tmp_path / config["train_labels_file"], dtype=str)
    assert t.listing_id.tolist() == ["000", "001"]


def test_legacy_comparison_only_dev_even_if_test_scores_higher():
    rows = pd.DataFrame(
        {
            "split": ["Dev", "test", "train"],
            "k": [4, 5, 6],
            "vectorization": ["word2vec"] * 3,
            "algorithm": ["kmeans"] * 3,
            "silhouette_cosine_mean": [0.21, 0.99, 0.89],
        }
    )
    assert best_k_by_experiment(rows).k.tolist() == [4]
    assert best_k_by_experiment(rows.drop(columns="silhouette_cosine_mean")).empty
    with pytest.raises(ValueError, match="split"):
        best_k_by_experiment(rows.drop(columns="split"))
