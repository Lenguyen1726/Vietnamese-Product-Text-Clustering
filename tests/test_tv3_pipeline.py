import numpy as np
import pandas as pd
from scipy import sparse

from src.clustering.agglomerative import fit_predict, predict
from src.evaluation.clustering_metrics import compute_clustering_metrics
from src.evaluation.experiment_comparison import (
    aggregate_experiment_results,
    select_candidate_configuration,
)
from src.vectorization.phobert_encoder import EncoderConfig, PhoBERTEncoder
from src.utils.experiment_io import VectorSpec, load_aligned_vectors


class FakeSentenceTransformer:
    max_seq_length = 256

    def encode(self, texts, **kwargs):
        rows = []
        for text in texts:
            seed = sum(ord(char) for char in text)
            rng = np.random.default_rng(seed)
            vector = rng.normal(size=768).astype(np.float32)
            vector /= np.linalg.norm(vector)
            rows.append(vector)
        return np.vstack(rows)


def test_phobert_encoder_keeps_row_mapping_and_marks_empty():
    encoder = PhoBERTEncoder(
        config=EncoderConfig(show_progress_bar=False),
        model=FakeSentenceTransformer(),
        segmenter=lambda text: text,
    )
    frame = pd.DataFrame({
        "listing_id": ["p1", "p2", "p3"],
        "clean_text": ["tai nghe bluetooth", "", "loa mini"],
    })
    vectors, mapping = encoder.encode_dataframe(frame)
    assert vectors.shape == (3, 768)
    assert mapping["listing_id"].tolist() == ["p1", "p2", "p3"]
    assert mapping["is_valid"].tolist() == [True, False, True]
    assert np.allclose(np.linalg.norm(vectors[[0, 2]], axis=1), 1.0, atol=1e-5)
    assert np.allclose(vectors[1], 0.0)



def test_phobert_encoder_reads_tv1_clean_text_and_merges_splits(tmp_path):
    frame = pd.DataFrame({
        "listing_id": ["0001", "0002", "0003"],
        "product_name": ["Máy A", "Máy B", "Máy C"],
        "clean_text": ["máy a mô tả a", "máy b mô tả b", "máy c mô tả c"],
        "tokens": ["máy_a mô_tả_a", "máy_b mô_tả_b", "máy_c mô_tả_c"],
    })
    splits = pd.DataFrame({
        "listing_id": ["0001", "0002", "0003"],
        "split": ["train", "dev", "test"],
    })
    input_csv = tmp_path / "listings_clean.csv"
    splits_csv = tmp_path / "splits.csv"
    frame.to_csv(input_csv, index=False, encoding="utf-8-sig")
    splits.to_csv(splits_csv, index=False, encoding="utf-8-sig")

    encoder = PhoBERTEncoder(
        config=EncoderConfig(show_progress_bar=False),
        model=FakeSentenceTransformer(),
        segmenter=lambda text: text,
    )
    vectors, mapping = encoder.encode_csv(
        input_csv=input_csv,
        output_dir=tmp_path / "vectors",
        splits_csv=splits_csv,
    )

    assert vectors.shape == (3, 768)
    assert mapping["listing_id"].tolist() == ["0001", "0002", "0003"]
    assert mapping["split"].tolist() == ["train", "dev", "test"]
    assert mapping["text_column"].eq("clean_text").all()
    assert mapping["row_index"].tolist() == [0, 1, 2]

def test_agglomerative_average_cosine_and_predict():
    X_train = np.asarray([
        [1.0, 0.0], [0.99, 0.01], [0.98, 0.02],
        [0.0, 1.0], [0.01, 0.99], [0.02, 0.98],
    ], dtype=np.float32)
    labels = fit_predict(X_train, n_clusters=2, max_distance_matrix_gb=0.1)
    assert len(labels) == 6
    assert len(np.unique(labels)) == 2

    X_new = np.asarray([[1.0, 0.01], [0.01, 1.0]], dtype=np.float32)
    predicted = predict(X_new, X_train, labels)
    assert predicted[0] == labels[0]
    assert predicted[1] == labels[3]


def test_cosine_metrics_return_expected_fields():
    X = np.asarray([
        [1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99],
    ], dtype=np.float32)
    labels = np.asarray([0, 0, 1, 1])
    metrics, details = compute_clustering_metrics(
        X, labels, ids=["a", "b", "c", "d"], return_samples=True
    )
    assert metrics["status"] == "ok"
    assert metrics["n_samples"] == 4
    assert metrics["n_clusters"] == 2
    assert metrics["min_cluster_size"] == 2
    assert metrics["max_cluster_size"] == 2
    assert metrics["silhouette_cosine"] > 0.8
    assert len(details) == 4


def test_experiment_comparison_selects_highest_dev_silhouette_then_smaller_k():
    raw = pd.DataFrame([
        {"split": "dev", "vectorization": "tfidf", "algorithm": "agglomerative",
         "k": 2, "seed": 0, "silhouette_cosine": 0.50,
         "compactness_cosine": 0.1, "separation_cosine": 0.7,
         "negative_silhouette_rate": 0.0, "status": "ok"},
        {"split": "dev", "vectorization": "tfidf", "algorithm": "agglomerative",
         "k": 3, "seed": 0, "silhouette_cosine": 0.50,
         "compactness_cosine": 0.1, "separation_cosine": 0.7,
         "negative_silhouette_rate": 0.0, "status": "ok"},
        {"split": "dev", "vectorization": "tfidf", "algorithm": "kmeans",
         "k": 2, "seed": 0, "silhouette_cosine": 0.40,
         "compactness_cosine": 0.2, "separation_cosine": 0.6,
         "negative_silhouette_rate": 0.1, "status": "ok"},
    ])
    comparison = aggregate_experiment_results(raw)
    selection = select_candidate_configuration(comparison)
    assert selection["global_candidate"]["algorithm"] == "agglomerative"
    assert int(selection["global_candidate"]["k"]) == 2


def test_common_vector_alignment_uses_listing_id_not_row_position(tmp_path):
    ids = ["p1", "p2", "p3", "p4"]
    splits = pd.DataFrame({
        "listing_id": ids,
        "split": ["train", "train", "dev", "dev"],
    })
    splits.to_csv(tmp_path / "splits.csv", index=False)

    # Different mapping order in each vectorization must be reconciled by listing_id.
    tfidf_order = ["p1", "p2", "p3", "p4"]
    w2v_order = ["p3", "p1", "p4", "p2"]
    pho_order = ["p2", "p4", "p1", "p3"]
    matrices = {
        "tfidf": np.asarray([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=np.float32),
        "word2vec": np.asarray([[0, 1], [1, 0], [0.1, 0.9], [0.9, 0.1]], dtype=np.float32),
        "phobert": np.asarray([[0.9, 0.1], [0.1, 0.9], [1, 0], [0, 1]], dtype=np.float32),
    }
    orders = {"tfidf": tfidf_order, "word2vec": w2v_order, "phobert": pho_order}
    specs = {}
    for name in orders:
        mapping_path = tmp_path / f"{name}_mapping.csv"
        if name == "tfidf":
            matrix_path = tmp_path / f"{name}.npz"
            sparse.save_npz(matrix_path, sparse.csr_matrix(matrices[name]))
            # TV1 currently writes `row` and does not include is_valid in vector_index.csv.
            pd.DataFrame({
                "listing_id": orders[name],
                "row": list(range(4)),
            }).to_csv(mapping_path, index=False)
        else:
            matrix_path = tmp_path / f"{name}.npy"
            np.save(matrix_path, matrices[name])
            pd.DataFrame({
                "listing_id": orders[name],
                "row_index": list(range(4)),
                "is_valid": [True] * 4,
            }).to_csv(mapping_path, index=False)
        specs[name] = VectorSpec(name, matrix_path, mapping_path)

    aligned, coverage, common_ids = load_aligned_vectors(
        specs, tmp_path / "splits.csv", common_only=True
    )
    assert common_ids == ids
    for _, (_, meta) in aligned.items():
        assert meta["listing_id"].tolist() == ids
    assert coverage["n_common_rows"].eq(4).all()
