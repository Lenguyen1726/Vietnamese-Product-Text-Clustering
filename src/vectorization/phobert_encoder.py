from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd


LOGGER = logging.getLogger("phobert_encoder")
DEFAULT_MODEL_ID = "bkai-foundation-models/vietnamese-bi-encoder"
EXPECTED_EMBEDDING_DIM = 768


@dataclass
class EncoderConfig:
    model_name: str = DEFAULT_MODEL_ID
    revision: Optional[str] = None
    batch_size: int = 32
    max_seq_length: int = 256
    device: Optional[str] = None
    normalize_embeddings: bool = True
    show_progress_bar: bool = True


class PhoBERTEncoder:
    """
    Frozen BKAI Vietnamese Bi-Encoder sentence encoder.

    The SentenceTransformer model card already defines the transformer + masked
    mean-pooling architecture. This class uses model.encode() instead of adding
    a second pooling layer. Input text is word-segmented with PyVi unless the
    caller explicitly marks it as already segmented.
    """

    def __init__(
        self,
        config: Optional[EncoderConfig] = None,
        model=None,
        segmenter: Optional[Callable[[str], str]] = None,
    ):
        self.config = config or EncoderConfig()
        self.model = model
        self.segmenter = segmenter

    def _load_model(self):
        if self.model is not None:
            return self.model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Thiếu sentence-transformers. Cài bằng: "
                "pip install -r requirements-tv3.txt"
            ) from exc

        kwargs = {}
        if self.config.device:
            kwargs["device"] = self.config.device
        if self.config.revision:
            kwargs["revision"] = self.config.revision

        LOGGER.info("Loading pretrained model: %s", self.config.model_name)
        self.model = SentenceTransformer(self.config.model_name, **kwargs)
        self.model.max_seq_length = int(self.config.max_seq_length)
        return self.model

    @staticmethod
    def _pyvi_segment(text: str) -> str:
        try:
            from pyvi import ViTokenizer
        except ImportError as exc:
            raise ImportError(
                "Thiếu PyVi để word-segment tiếng Việt. "
                "Cài bằng: pip install pyvi"
            ) from exc
        return ViTokenizer.tokenize(text)

    def segment_text(self, text: str, already_segmented: bool = False) -> str:
        value = str(text).strip()
        if not value:
            return ""
        if already_segmented:
            return value
        segmenter = self.segmenter or self._pyvi_segment
        segmented = segmenter(value)
        return " ".join(str(segmented).split())

    @staticmethod
    def _choose_text_column(frame: pd.DataFrame, requested: Optional[str]) -> str:
        if requested:
            if requested not in frame.columns:
                raise ValueError(
                    f"Không tìm thấy text column '{requested}'. "
                    f"Các cột hiện có: {list(frame.columns)}"
                )
            return requested
        for candidate in ("text_segmented", "clean_text", "text_clean", "text", "combined_text"):
            if candidate in frame.columns:
                return candidate
        if "title_clean" in frame.columns or "title_raw" in frame.columns:
            return "__composed_text__"
        raise ValueError(
            "Không tìm thấy cột văn bản. Cần text_segmented/text_clean/text hoặc title_clean/title_raw."
        )

    @staticmethod
    def _safe_text(value) -> str:
        if value is None or pd.isna(value):
            return ""
        return str(value).strip()

    def encode_texts(
        self,
        texts: Sequence[str],
        already_segmented: bool = False,
    ):
        model = self._load_model()
        n_rows = len(texts)
        vectors = np.zeros((n_rows, EXPECTED_EMBEDDING_DIM), dtype=np.float32)
        valid = np.zeros(n_rows, dtype=bool)
        reasons = ["empty_text"] * n_rows
        prepared = []
        prepared_positions = []

        for position, raw_text in enumerate(texts):
            text = self._safe_text(raw_text)
            if not text:
                continue
            try:
                segmented = self.segment_text(text, already_segmented=already_segmented)
            except Exception as exc:
                reasons[position] = f"segmentation_error:{type(exc).__name__}"
                continue
            if not segmented:
                reasons[position] = "empty_after_segmentation"
                continue
            prepared.append(segmented)
            prepared_positions.append(position)
            reasons[position] = ""

        if prepared:
            encoded = model.encode(
                prepared,
                batch_size=int(self.config.batch_size),
                show_progress_bar=bool(self.config.show_progress_bar),
                convert_to_numpy=True,
                normalize_embeddings=bool(self.config.normalize_embeddings),
            )
            encoded = np.asarray(encoded, dtype=np.float32)
            if encoded.ndim != 2 or encoded.shape[1] != EXPECTED_EMBEDDING_DIM:
                raise ValueError(
                    "BKAI Vietnamese Bi-Encoder phải trả vector 768 chiều; "
                    f"nhận shape={encoded.shape}."
                )
            if encoded.shape[0] != len(prepared):
                raise ValueError("Số vector đầu ra không khớp số văn bản đầu vào.")
            for local_idx, original_idx in enumerate(prepared_positions):
                vector = encoded[local_idx]
                if not np.isfinite(vector).all():
                    reasons[original_idx] = "non_finite_embedding"
                    continue
                norm = float(np.linalg.norm(vector))
                if norm <= 0:
                    reasons[original_idx] = "zero_embedding"
                    continue
                if self.config.normalize_embeddings:
                    vector = vector / norm
                vectors[original_idx] = vector
                valid[original_idx] = True

        return vectors, valid, reasons

    def encode_dataframe(
        self,
        frame: pd.DataFrame,
        id_column: str = "listing_id",
        text_column: Optional[str] = None,
        already_segmented: bool = False,
    ):
        if id_column not in frame.columns:
            raise ValueError(f"Dataset thiếu cột ID '{id_column}'.")
        selected_text_column = self._choose_text_column(frame, text_column)

        if selected_text_column == "__composed_text__":
            title_col = "title_clean" if "title_clean" in frame.columns else "title_raw"
            description_col = (
                "description_clean" if "description_clean" in frame.columns
                else "description_raw" if "description_raw" in frame.columns
                else None
            )
            texts = []
            for _, row in frame.iterrows():
                title = self._safe_text(row.get(title_col, ""))
                description = self._safe_text(row.get(description_col, "")) if description_col else ""
                texts.append(" ".join(part for part in (title, description) if part))
            selected_text_column = f"{title_col}+{description_col or 'no_description'}"
        else:
            texts = [self._safe_text(value) for value in frame[selected_text_column].tolist()]

        # A column explicitly named text_segmented is treated as pre-segmented.
        is_presegmented = already_segmented or "segment" in selected_text_column.lower()
        vectors, valid, reasons = self.encode_texts(texts, already_segmented=is_presegmented)

        ids = frame[id_column].astype(str).str.strip()
        if ids.eq("").any():
            raise ValueError("Dataset chứa listing_id rỗng.")
        if ids.duplicated().any():
            duplicate_ids = ids[ids.duplicated()].head(5).tolist()
            raise ValueError(f"Dataset có listing_id trùng: {duplicate_ids}")

        mapping = pd.DataFrame({
            "listing_id": ids,
            "row_index": np.arange(len(frame), dtype=int),
            "is_valid": valid,
            "invalid_reason": reasons,
            "text_column": selected_text_column,
            "text_char_count": [len(text) for text in texts],
            "model_id": self.config.model_name,
            "embedding_dim": EXPECTED_EMBEDDING_DIM,
        })
        for optional_col in ("product_group_id", "split", "source_url"):
            if optional_col in frame.columns:
                mapping[optional_col] = frame[optional_col].values
        return vectors, mapping

    def encode_csv(
        self,
        input_csv: Path,
        output_dir: Path,
        id_column: str = "listing_id",
        text_column: Optional[str] = None,
        splits_csv: Optional[Path] = None,
        already_segmented: bool = False,
    ):
        input_csv, output_dir = Path(input_csv), Path(output_dir)
        if not input_csv.exists():
            raise FileNotFoundError(f"Không tìm thấy Dataset: {input_csv}")
        output_dir.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(input_csv, dtype={id_column: str}, keep_default_na=False)
        if id_column not in frame.columns:
            raise ValueError(f"Dataset thiếu cột ID '{id_column}'.")
        frame[id_column] = frame[id_column].astype(str).str.strip()
        if frame[id_column].eq("").any():
            raise ValueError("Dataset chứa listing_id rỗng.")
        if frame[id_column].duplicated().any():
            duplicates = frame.loc[frame[id_column].duplicated(), id_column].head(5).tolist()
            raise ValueError(f"Dataset có listing_id trùng: {duplicates}")

        if splits_csv:
            splits_path = Path(splits_csv)
            if not splits_path.exists():
                raise FileNotFoundError(f"Không tìm thấy splits.csv: {splits_path}")
            split_frame = pd.read_csv(
                splits_path, dtype={"listing_id": str}, keep_default_na=False
            )
            if "listing_id" not in split_frame.columns:
                raise ValueError("splits.csv phải có cột listing_id.")
            split_frame["listing_id"] = split_frame["listing_id"].astype(str).str.strip()
            if split_frame["listing_id"].eq("").any():
                raise ValueError("splits.csv chứa listing_id rỗng.")
            split_col = next(
                (c for c in ("split", "subset", "partition", "set") if c in split_frame.columns),
                None,
            )
            if split_col is None:
                raise ValueError("splits.csv phải có cột split.")
            split_frame = split_frame[["listing_id", split_col]].rename(columns={split_col: "split"})
            split_frame["split"] = split_frame["split"].astype(str).str.strip().str.lower()
            split_frame["split"] = split_frame["split"].replace(
                {"validation": "dev", "valid": "dev", "val": "dev", "testing": "test"}
            )
            if split_frame["listing_id"].duplicated().any():
                raise ValueError("splits.csv có listing_id trùng.")
            invalid_splits = sorted(set(split_frame["split"]) - {"train", "dev", "test"})
            if invalid_splits:
                raise ValueError(
                    f"splits.csv có giá trị split không hợp lệ: {invalid_splits}"
                )
            if "split" in frame.columns:
                frame = frame.drop(columns=["split"])
            frame = frame.merge(split_frame, on="listing_id", how="left", validate="one_to_one")
            if frame["split"].isna().any() or frame["split"].astype(str).str.strip().eq("").any():
                missing_ids = frame.loc[
                    frame["split"].isna() | frame["split"].astype(str).str.strip().eq(""),
                    id_column,
                ].head(5).tolist()
                raise ValueError(
                    f"Có listing_id trong Dataset không có split tương ứng: {missing_ids}"
                )

        vectors, mapping = self.encode_dataframe(
            frame,
            id_column=id_column,
            text_column=text_column,
            already_segmented=already_segmented,
        )
        matrix_path = output_dir / "X_phobert.npy"
        mapping_path = output_dir / "phobert_mapping.csv"
        np.save(matrix_path, vectors, allow_pickle=False)
        mapping.to_csv(mapping_path, index=False, encoding="utf-8-sig")

        model_commit = None
        model = self._load_model()
        try:
            model_commit = model[0].auto_model.config._commit_hash
        except Exception:
            try:
                model_commit = model[0].auto_model.config._name_or_path
            except Exception:
                model_commit = None

        try:
            import sentence_transformers
            sentence_transformers_version = sentence_transformers.__version__
        except Exception:
            sentence_transformers_version = None
        try:
            import torch
            torch_version = torch.__version__
        except Exception:
            torch_version = None

        config_payload = {
            "config": asdict(self.config),
            "resolved_model_commit_or_path": model_commit,
            "embedding_dimension": EXPECTED_EMBEDDING_DIM,
            "pooling": "model-card SentenceTransformer masked mean pooling",
            "word_segmenter": "PyVi ViTokenizer unless text column is already segmented",
            "l2_normalized": bool(self.config.normalize_embeddings),
            "n_rows": int(len(mapping)),
            "n_valid_rows": int(mapping["is_valid"].sum()),
            "n_invalid_rows": int((~mapping["is_valid"]).sum()),
            "input_csv": str(input_csv),
            "text_column": str(mapping["text_column"].iloc[0]) if len(mapping) else text_column,
            "python_version": platform.python_version(),
            "sentence_transformers_version": sentence_transformers_version,
            "torch_version": torch_version,
        }
        with (output_dir / "phobert_encoder_config.json").open("w", encoding="utf-8") as file:
            json.dump(config_payload, file, ensure_ascii=False, indent=2)

        LOGGER.info("Saved matrix: %s | shape=%s", matrix_path, vectors.shape)
        LOGGER.info("Saved mapping: %s", mapping_path)
        LOGGER.info("Valid rows: %d/%d", int(mapping["is_valid"].sum()), len(mapping))
        return vectors, mapping


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Encode Vietnamese product listings with BKAI Vietnamese Bi-Encoder."
    )
    parser.add_argument("--input-csv", required=True, help="Path to listings_clean.csv")
    parser.add_argument("--output-dir", default="artifacts/vectors")
    parser.add_argument("--splits-csv", default=None)
    parser.add_argument("--id-column", default="listing_id")
    parser.add_argument("--text-column", default=None)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=None, help="Optional Hugging Face revision/commit.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--device", default=None, help="cpu, cuda, cuda:0; default is auto.")
    parser.add_argument(
        "--already-segmented",
        action="store_true",
        help="Use only when the selected text column has already been word-segmented by TV1.",
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args()
    config = EncoderConfig(
        model_name=args.model_name,
        revision=args.revision,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        device=args.device,
        normalize_embeddings=True,
        show_progress_bar=not args.no_progress,
    )
    encoder = PhoBERTEncoder(config=config)
    encoder.encode_csv(
        input_csv=Path(args.input_csv),
        output_dir=Path(args.output_dir),
        id_column=args.id_column,
        text_column=args.text_column,
        splits_csv=Path(args.splits_csv) if args.splits_csv else None,
        already_segmented=args.already_segmented,
    )


if __name__ == "__main__":
    main()
