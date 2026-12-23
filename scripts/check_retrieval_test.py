import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retrieval.search import RetrievalIndex, run_retrieval_experiment

idx = RetrievalIndex(k=6, seed=0)

results, comparison, by_category = run_retrieval_experiment(
    idx,
    top_k=5,
    query_split="test",
    allow_test=True
)

train = set(idx.ids[idx.train_mask])
test = set(idx.ids[idx.splits == "test"])

assert len(train) == 1750
assert len(test) == 375
assert set(results.listing_id) <= train
assert set(results.query_id) == test
assert not (results.query_id == results.listing_id).any()

for (_, mode), g in results.groupby(["query_id", "method"]):
    assert len(g) <= 5
    assert g.cosine_similarity.is_monotonic_decreasing
    if mode == "cluster":
        assert (g.cluster_id == g.query_cluster).all()

out = Path("artifacts/retrieval_train_only_test")
out.mkdir(parents=True, exist_ok=True)

for name, frame in [
    ("results", results),
    ("comparison", comparison),
    ("by_category", by_category)
]:
    frame.to_csv(out / f"{name}.csv", index=False)

print(comparison.to_string(index=False))
print("Train candidates:", len(train))
print("Test queries:", len(test))
print("Returned rows:", len(results))
