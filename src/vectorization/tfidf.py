# TF-IDF Unigram và Bigram. Chỉ fit trên Train để không rò rỉ dữ liệu.
import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.utils.io import save_csv


def build_vectorizer(ngram_range):
    # văn bản đã tách từ sẵn nên chỉ cần cắt theo khoảng trắng
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                           ngram_range=ngram_range, min_df=2, max_df=0.8,
                           max_features=20000, sublinear_tf=True)


def make_tfidf(df, splits):
    """df và splits phải cùng thứ tự dòng"""
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    train = df.loc[(splits["split"] == "train").values, "tokens"]

    vec = build_vectorizer((1, 2))
    vec.fit(train)
    X = vec.transform(df["tokens"])
    sparse.save_npz(config.X_TFIDF, X)
    joblib.dump(vec, config.VECTORIZER)

    index = splits[["listing_id", "split", "category_group"]].copy()
    index.insert(0, "row", range(len(index)))
    index["product_name"] = df["product_name"].values
    save_csv(index, config.VECTOR_INDEX)
    print(f"TF-IDF Unigram + Bigram: {X.shape} | fit trên {len(train)} bài Train")
