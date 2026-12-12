from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class VectorSpec:
    name: str
    matrix_path: Path
    mapping_path: Path


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")
    # Read identifiers as strings to preserve IDs such as 000123.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _find_column(frame: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> Optional[str]:
    lookup = {str(c).strip().lower(): c for c in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    if required:
        raise ValueError(
            f"Thiếu cột bắt buộc. Cần một trong {list(candidates)}; "
            f"các cột hiện có: {list(frame.columns)}"
        )
    return None


def _to_bool(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip().str.lower()
    return values.isin({"1", "true", "yes", "y", "valid"})


def _load_matrix(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy ma trận vector: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        matrix = sparse.load_npz(path)
    elif suffix == ".npy":
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        raise ValueError(f"Định dạng ma trận không hỗ trợ: {suffix}. Dùng .npz hoặc .npy.")
    if getattr(matrix, "ndim", 0) != 2:
        raise ValueError(f"Ma trận phải có 2 chiều, nhận được shape={getattr(matrix, 'shape', None)}")
    return matrix


def _row_validity(matrix) -> np.ndarray:
    n_rows = matrix.shape[0]
    if sparse.issparse(matrix):
        finite = np.ones(n_rows, dtype=bool)
        if matrix.data.size and not np.isfinite(matrix.data).all():
            coo = matrix.tocoo(copy=False)
            bad_rows = np.unique(coo.row[~np.isfinite(coo.data)])
            finite[bad_rows] = False
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    else:
        arr = np.asarray(matrix)
        finite = np.isfinite(arr).all(axis=1)
        safe = np.where(np.isfinite(arr), arr, 0.0)
        norms = np.linalg.norm(safe, axis=1)
    return finite & np.isfinite(norms) & (norms > 0)


def load_split_table(path: Path) -> pd.DataFrame:
    frame = _read_csv(Path(path))
    id_col = _find_column(frame, ["listing_id"])
    split_col = _find_column(frame, ["split", "subset", "partition", "set"])
    frame = frame[[id_col, split_col]].copy()
    frame.columns = ["listing_id", "split"]
    frame["listing_id"] = frame["listing_id"].astype(str).str.strip()
    frame["split"] = frame["split"].astype(str).str.strip().str.lower()
    frame["split"] = frame["split"].replace(
        {"validation": "dev", "valid": "dev", "val": "dev", "testing": "test"}
    )
    if frame["listing_id"].eq("").any():
        raise ValueError("splits.csv chứa listing_id rỗng.")
    if frame["listing_id"].duplicated().any():
        duplicates = frame.loc[frame["listing_id"].duplicated(), "listing_id"].head(5).tolist()
        raise ValueError(f"splits.csv có listing_id trùng: {duplicates}")
    allowed = {"train", "dev", "test"}
    unexpected = sorted(set(frame["split"]) - allowed)
    if unexpected:
        raise ValueError(f"Giá trị split không hợp lệ: {unexpected}; chỉ dùng train/dev/test.")
    counts = frame["split"].value_counts().to_dict()
    if counts.get("train", 0) == 0 or counts.get("dev", 0) == 0:
        raise ValueError(f"Cần có cả train và dev trong splits.csv. Số lượng hiện tại: {counts}")
    return frame


def load_matrix_with_mapping(
    matrix_path: Path,
    mapping_path: Path,
    split_table: pd.DataFrame,
) -> Tuple[object, pd.DataFrame]:
    matrix_path, mapping_path = Path(matrix_path), Path(mapping_path)
    matrix = _load_matrix(matrix_path)
    mapping = _read_csv(mapping_path)
    id_col = _find_column(mapping, ["listing_id"])
    mapping = mapping.copy()
    mapping["listing_id"] = mapping[id_col].astype(str).str.strip()
    if mapping["listing_id"].eq("").any():
        raise ValueError(f"{mapping_path} có listing_id rỗng.")
    if mapping["listing_id"].duplicated().any():
        duplicates = mapping.loc[mapping["listing_id"].duplicated(), "listing_id"].head(5).tolist()
        raise ValueError(f"{mapping_path} có listing_id trùng: {duplicates}")
    if len(mapping) != matrix.shape[0]:
        raise ValueError(
            f"Số dòng mapping ({len(mapping)}) không khớp số hàng ma trận "
            f"({matrix.shape[0]}): {matrix_path.name} / {mapping_path.name}"
        )

    row_col = _find_column(mapping, ["row_index", "vector_index", "matrix_row", "row", "index"], required=False)
    if row_col is not None:
        row_indices = pd.to_numeric(mapping[row_col], errors="raise").astype(int).to_numpy()
        if sorted(row_indices.tolist()) != list(range(matrix.shape[0])):
            raise ValueError(
                f"Cột {row_col} trong {mapping_path.name} phải là hoán vị 0..N-1."
            )
        order = np.argsort(row_indices, kind="stable")
        mapping = mapping.iloc[order].reset_index(drop=True)
        matrix = matrix[order]
        # Normalize accepted aliases (e.g. TV1's current `row`) to one
        # canonical column used by the rest of the pipeline.
        mapping["row_index"] = np.arange(len(mapping), dtype=int)
    else:
        mapping = mapping.reset_index(drop=True)
        mapping["row_index"] = np.arange(len(mapping), dtype=int)

    if "is_valid" in mapping.columns:
        declared_valid = _to_bool(mapping["is_valid"])
    else:
        declared_valid = pd.Series(True, index=mapping.index)

    numeric_valid = _row_validity(matrix)
    mapping["is_valid"] = declared_valid.to_numpy() & numeric_valid
    mapping["invalid_reason"] = ""
    mapping.loc[~declared_valid.to_numpy(), "invalid_reason"] = "invalid_in_source_mapping"
    mapping.loc[declared_valid.to_numpy() & ~numeric_valid, "invalid_reason"] = "non_finite_or_zero_vector"

    mapping = mapping.merge(
        split_table,
        on="listing_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_from_split"),
    )
    if mapping["split"].isna().any():
        missing = mapping.loc[mapping["split"].isna(), "listing_id"].head(5).tolist()
        raise ValueError(
            f"Có listing_id trong mapping không xuất hiện ở splits.csv: {missing}"
        )
    if "split_from_split" in mapping.columns:
        existing = mapping["split"].astype(str).str.lower()
        canonical = mapping["split_from_split"].astype(str).str.lower()
        conflict = existing.ne("") & existing.ne(canonical)
        if conflict.any():
            ids = mapping.loc[conflict, "listing_id"].head(5).tolist()
            raise ValueError(f"Split trong mapping không khớp splits.csv: {ids}")
        mapping["split"] = canonical
        mapping = mapping.drop(columns=["split_from_split"])

    return matrix, mapping


def load_aligned_vectors(
    specs: Mapping[str, VectorSpec],
    splits_path: Path,
    vectorizations: Optional[Sequence[str]] = None,
    common_only: bool = True,
):
    """
    Load matrices, join by listing_id, keep the same valid IDs for fair comparison,
    and L2-normalize every representation using the same rule.
    """
    selected = list(vectorizations or specs.keys())
    unknown = sorted(set(selected) - set(specs))
    if unknown:
        raise ValueError(f"Vectorization không được khai báo: {unknown}")

    split_table = load_split_table(Path(splits_path))
    loaded: Dict[str, Tuple[object, pd.DataFrame]] = {}
    valid_sets = {}
    coverage_rows = []

    for name in selected:
        spec = specs[name]
        matrix, mapping = load_matrix_with_mapping(
            spec.matrix_path, spec.mapping_path, split_table
        )
        valid_mapping = mapping.loc[mapping["is_valid"]].copy()
        valid_sets[name] = set(valid_mapping["listing_id"].astype(str))
        loaded[name] = (matrix, mapping)
        coverage_rows.append({
            "vectorization": name,
            "n_matrix_rows": int(matrix.shape[0]),
            "n_valid_rows": int(mapping["is_valid"].sum()),
            "n_invalid_rows": int((~mapping["is_valid"]).sum()),
        })

    if common_only:
        common_ids = set.intersection(*(valid_sets[name] for name in selected))
    else:
        common_ids = None

    # Preserve the order in the canonical split table, not the incidental file order.
    if common_ids is not None:
        ordered_ids = [
            str(item) for item in split_table["listing_id"].tolist()
            if str(item) in common_ids
        ]
    else:
        ordered_ids = None

    aligned = {}
    for name in selected:
        matrix, mapping = loaded[name]
        valid_mapping = mapping.loc[mapping["is_valid"]].copy()
        if common_only:
            wanted_ids = ordered_ids
        else:
            available = set(valid_mapping["listing_id"].astype(str))
            wanted_ids = [
                str(item) for item in split_table["listing_id"].tolist()
                if str(item) in available
            ]
        row_lookup = dict(zip(mapping["listing_id"].astype(str), mapping["row_index"].astype(int)))
        row_indices = [row_lookup[item] for item in wanted_ids]
        X = matrix[row_indices]
        X = normalize(X, norm="l2", axis=1, copy=True)
        meta = mapping.set_index("listing_id", drop=False).loc[wanted_ids].reset_index(drop=True)
        meta["row_index_aligned"] = np.arange(len(meta), dtype=int)
        aligned[name] = (X, meta)
        coverage_rows[-len(selected) + selected.index(name)]["n_common_rows"] = len(wanted_ids)

    coverage = pd.DataFrame(coverage_rows)
    if common_only and len(ordered_ids) == 0:
        raise ValueError("Không có listing_id hợp lệ chung giữa các vectorization.")
    return aligned, coverage, ordered_ids


def make_default_specs(
    tfidf_matrix: Path,
    tfidf_mapping: Path,
    word2vec_matrix: Path,
    word2vec_mapping: Path,
    phobert_matrix: Path,
    phobert_mapping: Path,
) -> Dict[str, VectorSpec]:
    return {
        "tfidf": VectorSpec("tfidf", Path(tfidf_matrix), Path(tfidf_mapping)),
        "word2vec": VectorSpec("word2vec", Path(word2vec_matrix), Path(word2vec_mapping)),
        "phobert": VectorSpec("phobert", Path(phobert_matrix), Path(phobert_mapping)),
    }
