"""Read-only data adapter for browsing and research. No model training here."""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np


def normalize_search(text):
    text = unicodedata.normalize("NFD", str(text).casefold().replace("đ", "d"))
    return "".join(c for c in text if not unicodedata.combining(c))


@dataclass
class Page:
    rows: list
    count: int
    page: int
    pages: int


class CatalogData:
    def __init__(self, index):
        self.index = index
        self.rows = list(np.flatnonzero(index.catalog_mask))
        self.normalized_names = {r: normalize_search(index.names[r]) for r in self.rows}
        self.categories = sorted({str(index.groups[r]) for r in self.rows})
        self.cluster_counts = Counter(int(index.labels[r]) for r in self.rows)

    def is_catalog_id(self, lid):
        return lid in self.index.id_to_idx and bool(
            self.index.catalog_mask[self.index.id_to_idx[lid]]
        )

    def find(self, query="", cluster="", category="", sort="name", page=1, page_size=12):
        i = self.index
        if cluster != "" and str(cluster) not in {str(c) for c in range(i.k)}:
            raise ValueError("Cụm lọc không hợp lệ.")
        if category and category not in self.categories:
            raise ValueError("Danh mục nguồn không hợp lệ.")
        if sort not in {"name", "cluster"}:
            raise ValueError("Thứ tự sắp xếp không hợp lệ.")
        words = normalize_search(query).split()
        picked = [
            r
            for r in self.rows
            if (cluster == "" or i.labels[r] == int(cluster))
            and (not category or i.groups[r] == category)
            and all(
                word in self.normalized_names[r] or word in str(i.ids[r]).casefold() for word in words
            )
        ]
        picked.sort(
            key=lambda r: (
                ((int(i.labels[r]),) if sort == "cluster" else ())
                + (self.normalized_names[r], str(i.ids[r]))
            )
        )
        pages = max(1, (len(picked) + page_size - 1) // page_size)
        page = max(1, min(int(page), pages))
        return Page(picked[(page - 1) * page_size : page * page_size], len(picked), page, pages)

    def source_composition(self, c):
        i = self.index
        return Counter(str(i.groups[r]) for r in self.rows if i.labels[r] == c)
