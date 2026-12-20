"""Regression tests for the app adapter; existing src/ and tests stay unchanged."""
import numpy as np
import pandas as pd
import pytest

from app.frozen_index import FrozenTrainIndex, EVALUATION, TOPICS
from app.views import CatalogViews
from src.retrieval.search import RetrievalIndex


@pytest.fixture(scope="module")
def views():
    return CatalogViews(FrozenTrainIndex(), TOPICS, EVALUATION)


def test_frozen_train_labels_and_caption_sources(views):
    labels = pd.read_csv(EVALUATION / "selected_train_labels.csv").set_index("listing_id")
    assert len(views.index.ids) == len(labels) == 1750
    assert np.array_equal(views.index.labels, labels.loc[views.index.ids, "cluster_id"])
    assert views.captions.caption.tolist() == pd.read_csv(TOPICS / "captions.csv").caption.tolist()
    assert len(views.series) == 9
    assert all(len(s["points"]) == 9 for s in views.series)
    assert all((TOPICS / "wordclouds" / f"cluster_{c}_wordcloud.png").is_file() for c in range(6))


def test_search_same_as_core_train_only(views):
    # The adapter must produce identical results to the real core on the same Train candidates.
    reference = RetrievalIndex()
    reference.valid &= np.isin(reference.ids, views.index.ids)
    for q in views.index.ids[::250]:
        for mode in ("global", "cluster"):
            a, b = views.index.search(mode, query_id=q), reference.search(mode, query_id=q)
            assert a.status == b.status == "ok"
            assert a.query_cluster == b.query_cluster
            assert a.results.listing_id.tolist() == b.results.listing_id.tolist()
            assert np.allclose(a.results.cosine_similarity, b.results.cosine_similarity, atol=1e-6)
            assert set(a.results.listing_id) <= set(views.index.ids)


def test_text_search_and_invalid(views):
    resp = views.index.search("global", query_text="laptop dell core i5 ram 8gb")
    assert resp.status == "ok" and len(resp.results) == 5
    assert set(resp.results.listing_id) <= set(views.index.ids)
    assert views.index.search("global", query_text="xyzqwvxyzqw").status == "invalid_query"
    assert views.index.search("global", query_id="missing").status == "unknown_query"


def test_views_and_exact_dev_means(views):
    for s in views.series:
        for p in s["points"]:
            original = views.experiments[(views.experiments.experiment_id == s["code"]) & (views.experiments.k == p["k"])].iloc[0]
            assert p["y"][0] == original.silhouette_cosine_mean
            assert p["y"][1] == original.compactness_cosine_mean
            assert p["y"][2] == original.separation_cosine_mean
    assert "WordCloud" in views.cluster(4)
    assert "Bài đăng lấy ngẫu nhiên" in views.cluster(4)
    assert "Cụm 4 - máy" in views.captions_view()
    assert views.search(lid=views.index.ids[0], mode="compare").count('class="result"') == 10
    assert "data-lines" in views.evaluation()
    assert 'eda-image' in views.data_quality()
