"""Kiểm tra toàn bộ truy vấn Dev; ứng viên chỉ thuộc Train."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.retrieval.search import RetrievalIndex, run_retrieval_experiment
import pandas as pd
idx=RetrievalIndex()
results, comparison, by_category = run_retrieval_experiment(idx)
train=set(idx.ids[idx.train_mask])
dev=set(idx.ids[idx.splits=="dev"])
assert set(results.listing_id)<=train
assert set(results.query_id)<=dev
assert not (results.query_id==results.listing_id).any()
for (_, mode), g in results.groupby(["query_id","method"]):
    assert len(g)<=5
    assert g.cosine_similarity.is_monotonic_decreasing
    if mode=="cluster":
        assert (g.cluster_id==g.query_cluster).all()
out=Path("artifacts/retrieval_train_only_dev")
out.mkdir(parents=True,exist_ok=True)
for name, frame in [("results",results),("comparison",comparison),("by_category",by_category)]:
    frame.to_csv(out/f"{name}.csv",index=False)
print(comparison.to_string(index=False))
print("Dev queries:",len(dev),"returned rows:",len(results))
