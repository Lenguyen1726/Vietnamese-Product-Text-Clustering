"""Regression: retrieval must fit only Train, not Dev/Test."""
import numpy as np
import pandas as pd
from src.retrieval import search

def test_retrieval_train_only(monkeypatch, tmp_path):
    ids = ["a","b","c","d","e","f"]
    X = np.array([[1.,0.],[.9,.1],[0.,1.],[.1,.9],[1.,1.],[1.,-.1]])
    np.save(tmp_path/"X.npy", X)
    pd.DataFrame({"listing_id":ids,"row_index":range(6)}).to_csv(tmp_path/"map.csv",index=False)
    pd.DataFrame({"listing_id":ids,"product_name":ids,"category_group":["x"]*6,"url":ids,"tokens":ids}).to_csv(tmp_path/"list.csv",index=False)
    p=tmp_path/"data/processed"; p.mkdir(parents=True)
    pd.DataFrame({"listing_id":ids,"split":["train"]*4+["dev","test"]}).to_csv(p/"splits.csv",index=False)
    monkeypatch.setattr(search,"ROOT",tmp_path)
    monkeypatch.setattr(search,"MATRIX_PATH",tmp_path/"X.npy")
    monkeypatch.setattr(search,"MAPPING_PATH",tmp_path/"map.csv")
    monkeypatch.setattr(search,"LISTINGS_PATH",tmp_path/"list.csv")
    def fit(x, **kwargs):
        assert x.shape == (4,2)
        assert np.allclose(np.linalg.norm(x,axis=1),1)
        return np.array([0,0,1,1])
    monkeypatch.setattr(search,"fit_predict",fit)
    idx=search.RetrievalIndex(k=2)
    assert (idx.labels>=0).all()
    result=idx.search("global",query_id="a")
    assert "a" not in result.results.listing_id.tolist()
    assert len(result.results)<=5

    for q in ids:
        for mode in ("global","cluster"):
            result=idx.search(mode,query_id=q)
            assert set(result.results.listing_id)<=set(ids[:4])
            assert q not in result.results.listing_id.tolist()
    results, comparison, _ = search.run_retrieval_experiment(idx)
    assert set(results.query_id)=={"e"}
    assert set(results.listing_id)<=set(ids[:4])
    import pytest
    with pytest.raises(ValueError):
        search.run_retrieval_experiment(idx,query_split="test")
    with pytest.raises(ValueError):
        idx.search("global",query_id="e",top_k=0)
