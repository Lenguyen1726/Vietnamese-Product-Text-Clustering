"""Check displayed facts against the independent, frozen Dev exports."""

import re
from html import unescape

import numpy as np
import pandas as pd
import pytest

from app.dev_data import APP_DATA, CODES, K_RANGE, validate_grid, validate_points
from app.frozen_index import EVALUATION, ROOT, TOPICS, FrozenTrainIndex
from app.topic_report import read_titles
from app.views import CatalogViews
from src.evaluation.dev_details import check_metrics
from src.topics.caption import count_phrase_support


@pytest.fixture(scope="module")
def view():
    return CatalogViews(FrozenTrainIndex(), TOPICS, EVALUATION)


def test_train_title_evidence_and_original_caption_are_traceable(view):
    assert view.titles.caption.is_unique
    for c, row in view.titles.iterrows():
        docs = view.index.info.loc[view.index.ids[view.index.labels == c]]
        assert 2 <= len(row.caption.split()) <= 5
        assert count_phrase_support(row.caption, docs.product_name) == row.title_count >= 2
        assert count_phrase_support(row.caption, docs.clean_text) == row.support_count >= 2
        for example in row.example_ids.split("|"):
            assert count_phrase_support(row.caption, [docs.loc[example, "product_name"]]) == 1
            assert example in view.cluster(c)
        assert view.name(c) == row.caption
    assert "251/396 bài chứa từ khóa dự phòng" in view.captions_view()
    assert "Cụm 4 - máy" in view.captions_view()
    assert "Mô tả gốc" in view.product_detail(str(view.index.ids[0]))


@pytest.mark.parametrize("bad", ["unknown", "version", "examples"])
def test_invalid_caption_link_is_rejected(view, tmp_path, bad):
    copy = view.titles.copy()
    if bad == "unknown":
        copy.at[0, "example_ids"] = "bad1|bad2"
    if bad == "version":
        copy.at[0, "run_id"] = "other"
    if bad == "examples":
        copy.at[0, "example_ids"] = "one"
    path = tmp_path / "titles.csv"
    copy.to_csv(path)
    with pytest.raises(ValueError):
        read_titles(view.index, path)


@pytest.mark.parametrize("k", K_RANGE)
def test_equal_footing_bars_and_both_units_at_same_k(view, k):
    original = pd.read_csv(EVALUATION / "clustering_metrics.csv")
    selected = original[original.k.eq(k) & original.seed.eq(0) & original.split.eq("dev")]
    for unit in ("count", "rate"):
        body = view.evaluation(k=k, unit=unit)
        assert "đối chứng" not in body and "đối chứng" not in view.methodology()
        assert 'class="neg-table"' in body
        matches = dict(re.findall('data-code="(T[1-9])" data-count="([0-9]+)"', body))
        assert set(matches) == set(CODES)
        for r in selected.itertuples():
            assert int(matches[r.experiment_id]) == r.n_negative_silhouette
            assert f"{r.negative_silhouette_rate:.2%}".replace(".", ",") in body
            assert f"/diagnostics?experiment={r.experiment_id}&k={k}&sort=negative" in unescape(
                body
            )


def test_negative_ids_and_distances_match_saved_core_for_all_runs(view):
    original = pd.read_csv(EVALUATION / "negative_silhouette_cases.csv")
    original = original.loc[original.seed.eq(0) & original.split.eq("dev")]
    for (code, k), metric in view.dev.grid.iterrows():
        rows = view.dev.cases(code, k, "negative", "")
        expected = original.loc[original.run_id.eq(metric.run_id)].set_index("listing_id")
        assert set(rows.index) == set(expected.index)
        assert len(rows) == metric.n_negative_silhouette
        for col in ("silhouette", "a_i", "b_i", "cluster_id", "nearest_other_cluster"):
            np.testing.assert_allclose(rows[col], expected.loc[rows.index, col], atol=1e-8)
        near = view.dev.cases(code, k, "near", "")
        assert near.silhouette.abs().is_monotonic_increasing
        assert near.a_i.notna().all()
        assert set(near.index).isdisjoint(view.index.ids)
        assert len(near) + metric.n_singleton_samples == metric.n_samples
        assert (view.dev.cases(code, k, "positive", "").silhouette >= 0).all()
        html = view.diagnostics(code, k)
        assert html.count('class="pair-box') == 2
        assert html.count('class="cloud"') == (2 if metric.run_id == view.index.run_id else 0)


def test_boundary_example_and_empty_filter(view):
    html = view.diagnostics("T3", 6, "negative", q="ct136316016")
    assert "Phụ kiện máy quay Sony" in html
    assert "a(i) = 0.260209" in html and "s(i) = -0.163886" in html
    assert "Cụm 2" in html and "Cụm 1" in html
    assert "Không có bài phù hợp" in view.diagnostics(q="not-a-real-product-xx")
    assert "ngoài danh sách" not in view.diagnostics(page=999)
    assert "Gần 0 nhất" in view.diagnostics()
    split = pd.read_csv(ROOT / "data/processed/splits.csv")
    for bad in [str(view.index.ids[0]), split.loc[split.split.eq("test"), "listing_id"].iloc[0]]:
        with pytest.raises(ValueError):
            view.diagnostics(lid=bad)


@pytest.mark.parametrize("kw", [{"experiment": "T10"}, {"k": 1}, {"sort": "test"}, {"k": 11}])
def test_reject_nonexistent_filters(view, kw):
    with pytest.raises(ValueError):
        view.diagnostics(**kw)


@pytest.mark.parametrize("case", ["n", "label", "split", "duplicate", "rate"])
def test_reject_invalid_seed_table(case):
    metrics = pd.read_csv(EVALUATION / "clustering_metrics.csv")
    if case == "duplicate":
        metrics = pd.concat([metrics, metrics.iloc[:1]])
    if case == "split":
        metrics.at[0, "split"] = "test"
    if case == "label":
        metrics.at[0, "vectorization"] = "word2vec"
    if case == "n":
        metrics.at[0, "n_samples"] = 400
    if case == "rate":
        metrics.at[0, "negative_silhouette_rate"] = 0.003
    with pytest.raises(ValueError):
        validate_grid(metrics)


def test_reject_wrong_point_data_and_metric_source(view):
    points = pd.read_csv(APP_DATA / "dev_points.csv")
    for col, value in [
        ("listing_id", "unseen"),
        ("silhouette", -1.0),
        ("nearest_other_cluster", points.at[0, "cluster_id"]),
    ]:
        damaged = points.copy()
        damaged.at[0, col] = value
        with pytest.raises(ValueError):
            validate_points(damaged, view.dev.grid, view.dev.listings.index)
    metric = view.dev.grid.iloc[0].copy()
    check_metrics(metric, metric)
    bad = metric.copy()
    bad["compactness_cosine"] += 0.02
    with pytest.raises(ValueError):
        check_metrics(bad, metric)


def test_check_origin_for_missing_terms_and_singletons(view, tmp_path):
    from app.dev_data import DevData

    data = DevData(EVALUATION, tmp_path)
    assert not data.ready
    assert read_titles(view.index, tmp_path / "missing.csv") is None
    assert not set(view.dev.listings.index).intersection(view.index.ids)
    with pytest.raises(ValueError):
        view.evaluation(k=6, unit="invalid")
    with pytest.raises(ValueError):
        view.evaluation(k=17, unit="count")


def test_details_use_original_functions_and_exclude_test(monkeypatch):
    from src.evaluation import dev_details
    from src.evaluation.clustering_metrics import compute_clustering_metrics

    # A tiny, hand-made Dev fixture exercises the public helper in isolation.
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.95, 0.05], [0.1, 0.9], [0.0, 1.0]])
    ids = ["a", "b", "c", "d", "e", "f"]
    meta = pd.DataFrame({"listing_id": ids, "split": ["train"] * 2 + ["dev"] * 4})
    text = pd.DataFrame({"clean_text": ["tivi phòng khách", "đồng hồ"]}, index=ids[:2])
    monkeypatch.setattr(dev_details, "EXPERIMENTS", {("word2vec", "kmeans"): "T3"})
    rows = []
    metrics = []
    for k in range(2, 11):
        tag = f"demo{k}"
        group = meta.assign(
            cluster_id=[0, 1, 0, 0, 1, 1],
            run_id=tag,
            algorithm="kmeans",
            vectorization="word2vec",
            k=k,
            seed=0,
        )
        rows.append(group)
        values = compute_clustering_metrics(vectors[2:], [0, 0, 1, 1])
        metrics.append(
            dict(
                values,
                run_id=tag,
                experiment_id="T3",
                split="dev",
                algorithm="kmeans",
                vectorization="word2vec",
                k=k,
                seed=0,
            )
        )
    grid = pd.concat(rows, ignore_index=True)
    runs = pd.DataFrame(metrics)
    args = (runs, text, {"word2vec": (vectors, meta)})
    points, terms = dev_details.analyse(grid, *args)
    assert len(points) == 36 and not set(points.listing_id).intersection(ids[:2])
    assert set(terms.keyword).issuperset({"tivi", "đồng hồ"})
    for bad in (grid.assign(split="test"), grid.iloc[1:], grid.assign(k=4), grid.assign(seed=1)):
        with pytest.raises(ValueError):
            dev_details.analyse(bad, *args)
