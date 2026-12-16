import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

from rank_bm25 import BM25Okapi

from app.ingestion.schemas import FinancialRecord
from app.retrieval.filters import SearchFilters
from app.retrieval.record_utils import record_metadata, record_text


@dataclass(frozen=True)
class BM25SearchResult:
    """A keyword-search result with its source metadata and BM25 score."""

    record_id: str
    text: str
    metadata: Dict[str, object]
    score: float


class BM25Index:
    """In-memory BM25 index for normalized financial records."""

    def __init__(self) -> None:
        self._records_by_document: Dict[str, List[BM25SearchResult]] = {}
        self._records: List[BM25SearchResult] = []
        self._tokens: List[List[str]] = []
        self._token_sets: List[Set[str]] = []
        self._model: Optional[BM25Okapi] = None

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

    def index_records(self, records: Sequence[FinancialRecord]) -> int:
        """Replace one document's records in the index without creating duplicates."""
        if not records:
            return 0

        document_records = self._records_for_document(records)
        document_id = records[0].document_id
        self._records_by_document[document_id] = document_records
        self.rebuild()
        return len(document_records)

    @staticmethod
    def _records_for_document(records: Sequence[FinancialRecord]) -> List[BM25SearchResult]:
        document_ids = {record.document_id for record in records}
        if len(document_ids) != 1:
            raise ValueError("All records in one indexing operation must share a document_id.")

        document_id = records[0].document_id
        return [
            BM25SearchResult(
                record_id=f"{document_id}_{index}",
                text=record_text(record),
                metadata=record_metadata(record),
                score=0.0,
            )
            for index, record in enumerate(records)
        ]

    def load_processed_directory(self, processed_dir: Path) -> List[FinancialRecord]:
        """Rebuild the in-memory keyword index from persisted normalized record files."""
        grouped_records: Dict[str, List[FinancialRecord]] = {}
        for path in sorted(processed_dir.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise ValueError(f"Processed document must contain a JSON list: {path}")
            for item in payload:
                if not isinstance(item, dict):
                    raise ValueError(f"Processed record must be a JSON object: {path}")
                record_data = {key: value for key, value in item.items() if key != "record_id"}
                record = FinancialRecord.model_validate(record_data)
                grouped_records.setdefault(record.document_id, []).append(record)

        self._records_by_document = {
            document_id: self._records_for_document(records)
            for document_id, records in grouped_records.items()
        }
        self.rebuild()
        return [
            record
            for records in grouped_records.values()
            for record in records
        ]

    def rebuild(self) -> None:
        """Rebuild BM25 scores from the current in-memory document records."""
        self._records = sorted(
            (
                record
                for records in self._records_by_document.values()
                for record in records
            ),
            key=lambda record: record.record_id,
        )
        self._tokens = [self._tokenize(record.text) for record in self._records]
        self._token_sets = [set(tokens) for tokens in self._tokens]
        self._model = BM25Okapi(self._tokens) if any(self._tokens) else None

    def delete_document(self, document_id: str) -> int:
        """Remove a document from the index and rebuild the keyword model."""
        removed = self._records_by_document.pop(document_id, [])
        if removed:
            self.rebuild()
        return len(removed)

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        bank: Optional[str] = None,
        category: Optional[str] = None,
        channel: Optional[str] = None,
        document_id: Optional[str] = None,
        effective_date: Optional[str] = None,
        effective_date_from: Optional[str] = None,
        effective_date_to: Optional[str] = None,
        source_updated_date: Optional[str] = None,
        source_updated_date_from: Optional[str] = None,
        source_updated_date_to: Optional[str] = None,
    ) -> List[BM25SearchResult]:
        """Search by keyword relevance, with the same metadata filters as vector search."""
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty.")
        if limit < 1:
            raise ValueError("Search limit must be at least 1.")

        filters = SearchFilters(
            bank=bank,
            category=category,
            channel=channel,
            document_id=document_id,
            effective_date=effective_date,
            effective_date_from=effective_date_from,
            effective_date_to=effective_date_to,
            source_updated_date=source_updated_date,
            source_updated_date_from=source_updated_date_from,
            source_updated_date_to=source_updated_date_to,
        )
        query_tokens = list(dict.fromkeys(self._tokenize(query)))
        if self._model is None or not query_tokens:
            return []

        scores = self._model.get_scores(query_tokens)
        candidates = [
            BM25SearchResult(
                record_id=record.record_id,
                text=record.text,
                metadata=record.metadata,
                score=float(score),
            )
            for record, token_set, score in zip(
                self._records,
                self._token_sets,
                scores,
            )
            if filters.matches(record.metadata) and token_set.intersection(query_tokens)
        ]
        candidates.sort(key=lambda result: (-result.score, result.record_id))
        return candidates[:limit]
