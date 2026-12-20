"""Audit split integrity and cross-split duplicates without changing data."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.retrieval.search import _norm_title, DUP_JACCARD
d=pd.read_csv("data/processed/listings_clean.csv",dtype={"listing_id":str})
s=pd.read_csv("data/processed/splits.csv",dtype={"listing_id":str})
assert d.listing_id.is_unique and s.listing_id.is_unique
assert set(d.listing_id)==set(s.listing_id)
d=d.merge(s[["listing_id","split"]],on="listing_id",validate="one_to_one")
assert set(d.split)=={"train","dev","test"}
out=Path("artifacts/data_split_audit"); out.mkdir(parents=True,exist_ok=True)
print(d.split.value_counts().to_string())
for col in ["url","clean_text","product_name"]:
    a=d[d[col].notna() & d[col].ne("")]
    keys=a.groupby(col).split.nunique()
    keys=keys[keys>1].index
    a[a[col].isin(keys)][["listing_id","split","product_name","url"]].to_csv(out/f"cross_{col}.csv",index=False)
    print(col,"cross-split exact keys:",len(keys))
tokens=[set(str(x).split()) for x in d.tokens.fillna("")]
titles=[_norm_title(x) for x in d.product_name]
splits=d.split.tolist(); groups=d.category_group.tolist(); ids=d.listing_id.tolist()
rows=[]
for i,a in enumerate(tokens):
    for j in range(i+1,len(tokens)):
        if splits[i]==splits[j]: continue
        b=tokens[j]
        same=bool(titles[i] and titles[i]==titles[j] and groups[i]==groups[j])
        if not same and (not a or not b or min(len(a),len(b))/max(len(a),len(b))<DUP_JACCARD): continue
        score=len(a&b)/len(a|b) if a or b else 0
        if same or score>=DUP_JACCARD:
            rows.append((ids[i],splits[i],ids[j],splits[j],same,score,d.product_name.iloc[i],d.product_name.iloc[j]))
pd.DataFrame(rows,columns=["id_a","split_a","id_b","split_b","same_normalized_title_category","token_jaccard","title_a","title_b"]).to_csv(out/"near_duplicate_candidates.csv",index=False)
print("Cross-split candidate pairs:",len(rows))
