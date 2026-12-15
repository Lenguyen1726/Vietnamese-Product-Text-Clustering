"""Kiểm thử phần TV1: nhất quán Dataset, thẳng hàng ma trận vector, TF-IDF."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.data.validate import check_dataset_consistency, check_vector_alignment, raise_if_failed
from src.data.split import check_split_ratio
from src.vectorization.tfidf import add_validity_columns, build_vector_index, build_vectorizer


def make_frames(n=6):
    df = pd.DataFrame({
        "listing_id": [f"ct{i}" for i in range(n)],
        "product_name": [f"sp {i}" for i in range(n)],
        "description": ["mô tả"] * n,
        "category": ["Laptop"] * n,
        "category_group": ["Laptop"] * n,
        "clean_text": ["văn bản sạch"] * n,
        "tokens": ["laptop dell i5"] * n,
    })
    splits = pd.DataFrame({"listing_id": df["listing_id"], "category_group": df["category_group"],
                           "split": ["train", "train", "dev", "test", "train", "train"][:n]})
    return df, splits


def test_dataset_consistency_ok():
    df, splits = make_frames()
    assert check_dataset_consistency(df, splits)["passed"].all()


def test_dataset_consistency_detects_order_change():
    df, splits = make_frames()
    report = check_dataset_consistency(df, splits.iloc[::-1].reset_index(drop=True))
    assert not report["passed"].all()
    with pytest.raises(ValueError):
        raise_if_failed(report)


def test_vector_alignment_detects_wrong_row_count_and_order():
    df, _ = make_frames()
    X = np.ones((len(df), 3), dtype=np.float32)
    mapping = pd.DataFrame({"row_index": range(len(df)), "listing_id": df["listing_id"]})
    assert check_vector_alignment("w2v", X, mapping, df)["passed"].all()
    bad = mapping.iloc[::-1].reset_index(drop=True)
    assert not check_vector_alignment("w2v", X, bad, df)["passed"].all()
    assert not check_vector_alignment("w2v", X[:-1], mapping, df)["passed"].all()


def test_vector_index_convention():
    df, splits = make_frames()
    X = sparse.csr_matrix(np.array([[1, 0], [0, 0]] + [[1, 1]] * 4, dtype=float))
    index = build_vector_index(df, splits, X)
    assert index["row_index"].tolist() == list(range(len(df)))
    assert index["is_valid"].tolist() == [True, False, True, True, True, True]
    full = add_validity_columns(index, {"word2vec": np.ones(len(df), dtype=bool)})
    assert full["valid_word2vec"].all() and full["valid_phobert"].isna().all()
    assert not full.loc[1, "valid_all"]


def test_tfidf_fit_only_on_train():
    train = pd.Series(["a b", "a b", "a c", "a c"])
    vec = build_vectorizer((1, 1)).fit(train)
    assert "z" not in vec.vocabulary_
    assert vec.transform(["z z"]).nnz == 0  # từ chưa thấy ở Train -> vector 0, không lỗi


def test_split_ratio_check():
    splits = pd.DataFrame({"split": ["train"] * 70 + ["dev"] * 15 + ["test"] * 15})
    assert check_split_ratio(splits)["train"] == 0.7
    with pytest.raises(ValueError):
        check_split_ratio(pd.DataFrame({"split": ["train"] * 50 + ["dev"] * 25 + ["test"] * 25}))
