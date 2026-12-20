"""Caption acceptance tests for the group's Train-only topic protocol."""

import pandas as pd
import pytest

from src.topics.title_captions import build_title_captions


def fixture():
    return pd.DataFrame(
        {
            "listing_id": ["a", "b", "c", "d", "e", "f"],
            "split": ["train"] * 6,
            "cluster_id": [0, 0, 0, 1, 1, 1],
            "product_name": [
                "Máy ảnh Sony",
                "Máy ảnh Canon",
                "Máy ảnh cũ",
                "Máy ảnh compact",
                "Máy ảnh mini",
                "Máy ảnh xưa",
            ],
            "clean_text": [
                "máy ảnh sony",
                "máy ảnh canon",
                "máy ảnh cũ",
                "máy ảnh compact",
                "máy ảnh mini",
                "máy ảnh xưa",
            ],
        }
    )


def test_title_requires_unique_phrases_and_falls_back():
    data = fixture()
    result = build_title_captions(data)
    assert result.caption.is_unique
    assert result.iloc[0].caption == "máy ảnh"
    assert result.iloc[0].title_count == 3
    assert result.iloc[1].needs_review
    assert result.iloc[1].support_count == 0
    assert not result.iloc[1].example_ids


@pytest.mark.parametrize("kind", ["duplicate", "foreign", "blank_id", "empty"])
def test_title_rejects_unsafe_sources(kind):
    data = fixture()
    if kind == "duplicate":
        data.at[1, "listing_id"] = "a"
    if kind == "foreign":
        data.at[2, "split"] = "dev"
    if kind == "blank_id":
        data.at[3, "listing_id"] = ""
    if kind == "empty":
        data = data.iloc[:0]
    with pytest.raises(ValueError):
        build_title_captions(data)


def test_short_titles_are_explicitly_flagged_for_review():
    data = fixture()
    data["product_name"] = "máy"
    result = build_title_captions(data)
    assert result.needs_review.all()
    assert result.title_count.eq(0).all()
    assert result.support_count.eq(0).all()
