"""What is in the index: the filings in date order and every chunk by id."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from credit_agreement_rag.models import ManifestEntry
from credit_agreement_rag.store import CHUNKS_FILE

from agentic_credit_rag.models import Chunk, DocumentInfo


class IndexCatalog:
    """``DocumentCatalog`` built from the corpus manifest and an index's ``chunks.jsonl``."""

    def __init__(self, entries: Iterable[ManifestEntry], chunks: Iterable[Chunk]) -> None:
        self._documents = sorted(
            (
                DocumentInfo(
                    doc_id=e.id,
                    title=e.title,
                    doc_date=e.doc_date,
                    has_conformed_copy=e.has_conformed_copy,
                )
                for e in entries
            ),
            key=lambda d: d.doc_date,
        )
        # Chunks are saved filing by filing, in reading order.
        self._by_doc: dict[str, list[Chunk]] = {}
        self._position: dict[str, tuple[str, int]] = {}
        for chunk in chunks:
            siblings = self._by_doc.setdefault(chunk.doc_id, [])
            self._position[chunk.chunk_id] = (chunk.doc_id, len(siblings))
            siblings.append(chunk)

    @classmethod
    def load(cls, entries: Iterable[ManifestEntry], index_dir: Path) -> IndexCatalog:
        lines = (index_dir / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()
        return cls(entries, (Chunk.model_validate_json(line) for line in lines if line.strip()))

    def __len__(self) -> int:
        return len(self._position)

    def documents(self) -> Sequence[DocumentInfo]:
        return tuple(self._documents)

    def chunk(self, chunk_id: str) -> Chunk | None:
        found = self._position.get(chunk_id)
        return None if found is None else self._by_doc[found[0]][found[1]]

    def neighbors(self, chunk_id: str, n: int) -> list[Chunk]:
        found = self._position.get(chunk_id)
        if found is None:
            return []
        doc_id, i = found
        return self._by_doc[doc_id][max(0, i - n) : i + n + 1]
