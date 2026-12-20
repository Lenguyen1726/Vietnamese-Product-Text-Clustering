import pandas as pd
import numpy as np
from src.vectorization.word2vec import compute_oov_stats
from src.topics.keywords import extract_keywords
from src.topics.wordcloud import generate_wordclouds

def test_oov_stats():
    frame = pd.DataFrame(dict(split=["train","dev"], n_tokens=[2,2], n_oov=[0,2], has_vector=[True,False], oov_rate=[0.,1.]))
    result = compute_oov_stats(frame).set_index("split")
    assert result.loc["all","token_oov_rate"] == .5
    assert result.loc["dev","n_docs_no_vector"] == 1

def test_empty_cluster_keywords():
    with np.errstate(divide="raise", invalid="raise"):
        result = extract_keywords(["", "máy ảnh"], [0,1])
    assert set(result.cluster_id) == {1}

def test_wordcloud_invalid_weights(tmp_path):
    frame = pd.DataFrame(dict(cluster_id=[0,0],keyword=["máy ảnh","lỗi"],weight=[1.,float("inf")]))
    assert generate_wordclouds(frame,tmp_path)[0]
