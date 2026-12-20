"""Run against the local CORE-VERIFIED exports without fitting or writing results."""

import json
import re
from html import unescape
from shutil import copyfile

import numpy as np
import pandas as pd
import pytest

from app.explore import MEASURES, dev_series
from app.frozen_index import EVALUATION, TOPICS, FrozenTrainIndex
from app.views import CatalogViews


@pytest.fixture(scope="module")
def view():
    return CatalogViews(FrozenTrainIndex(), TOPICS, EVALUATION)


def test_schematic_exact_catalog_counts(view):
    body = view.overview()
    counts = {int(c): int(n) for c, n in re.findall('data-c="([0-9]+)" data-n="([0-9]+)"', body)}
    assert counts == view.catalog.cluster_counts
    assert sum(counts.values()) == view.cfg["n_train"]
    assert body.count("data-detail=") == view.index.k
    assert "minh họa quy mô cụm" in body


def test_saved_deduplicates_and_rejects_foreign_ids(view):
    first, second = view.index.ids[:2]
    html = view.saved(f"{second},{first},{second},<script>,unknown")
    assert html.count('class="result"') == 2
    assert html.index(second) < html.index(first)
    assert "<script>" not in html and "unknown" not in html
    assert "chưa lưu" in view.saved("nonexistent")


def test_suggestions_match_search_and_are_catalog_only(view):
    matches = view.suggest("may anh")
    assert matches == view.suggest("máy ảnh")
    assert 0 < len(matches) <= 6
    assert all(view.catalog.is_catalog_id(item["id"]) for item in matches)
    assert not view.suggest("zzzxxxnohits")
    assert view.suggest(str(view.index.ids[0]))[0]["id"] == str(view.index.ids[0])


def test_compare_by_id_uses_the_actual_rankings(view):
    q = "ct136340760"
    body = view.search(lid=q, mode="compare")
    frames = [view.index.search(m, query_id=q).results for m in ("global", "cluster")]
    a, b = [set(r.listing_id) for r in frames]
    assert body.count('class="rank-row both"') == len(a & b)
    assert body.count('class="rank-row single"') == len(a ^ b)
    assert "data-only-unique" in body
    assert 'class="ranking"' not in view.search(lid=q, mode="global")
    for df in frames:
        for row in df.itertuples():
            assert f"{row.cosine_similarity:.4f}" in body
            assert row.listing_id in body


def test_visual_comparison_is_dev_only_and_preserves_all_means(view):
    html = view.evaluation()
    payload = json.loads(unescape(re.search('data-lines="([^"]+)"', html).group(1)))
    original = view.experiments.set_index(["experiment_id", "k"])
    for s in payload:
        for p in s["points"]:
            row = original.loc[(s["code"], p["k"])]
            assert p["n"] == row.n_runs
            for j, (key, _) in enumerate(MEASURES):
                assert p["y"][j] == row[key + "_mean"]
                sd = row.get(key + "_std", np.nan)
                if pd.isna(sd):
                    assert p["sd"][j] is None
                else:
                    assert p["sd"][j] == sd
    assert len(payload) == 9 and sum(len(s["points"]) for s in payload) == 81


@pytest.mark.parametrize("bad", ["wrong_split", "duplicate", "missing", "nan"])
def test_invalid_chart_data_fails_explicitly(view, bad):
    df = view.experiments.copy()
    if bad == "wrong_split":
        df.at[0, "split"] = "test"
    elif bad == "duplicate":
        df = pd.concat([df, df.head(1)])
    elif bad == "missing":
        df = df.iloc[1:]
    else:
        df.at[0, "silhouette_cosine_mean"] = np.nan
    with pytest.raises(ValueError):
        dev_series(df)


def test_missing_wordcloud_leaves_text_and_examples(view, tmp_path):
    for file in ("captions.csv", "keywords.csv", "representatives.csv"):
        copyfile(TOPICS / file, tmp_path / file)
    fallback = CatalogViews(view.index, tmp_path, EVALUATION)
    content = fallback.cluster(4)
    assert "WordCloud chưa có" in content
    assert fallback.name(4) in content
    assert "Bài đăng lấy ngẫu nhiên" in content
    assert "/wordcloud?c=" not in fallback.overview()
