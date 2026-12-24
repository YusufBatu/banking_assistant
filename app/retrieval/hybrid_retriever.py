from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set

from app.core.config import settings
from app.ingestion.schemas import FinancialRecord
from app.retrieval.bm25_index import BM25Index
from app.retrieval.reranker import CandidateReranker
from app.retrieval.vector_store import ChromaVectorStore
from app.services.tariff_matching import expand_bm25_query


class RankedCandidate(Protocol):
    record_id: str
    text: str
    metadata: Dict[str, Any]


@dataclass(frozen=True)
class HybridSearchResult:
    """A reciprocal-rank-fused result from semantic and keyword retrieval."""

    record_id: str
    text: str
    metadata: Dict[str, Any]
    score: float
    reranker_score: Optional[float] = None


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RankedCandidate]],
    limit: int = 10,
    rank_constant: int = 60,
) -> List[HybridSearchResult]:
    """Fuse ranked lists without comparing their unrelated raw scores."""
    if limit < 1:
        raise ValueError("Fusion limit must be at least 1.")
    if rank_constant < 1:
        raise ValueError("RRF rank_constant must be at least 1.")

    scores: Dict[str, float] = {}
    candidates: Dict[str, RankedCandidate] = {}
    for ranking in rankings:
        seen: Set[str] = set()
        rank = 0
        for candidate in ranking:
            if candidate.record_id in seen:
                continue
            seen.add(candidate.record_id)
            rank += 1
            candidates.setdefault(candidate.record_id, candidate)
            scores[candidate.record_id] = scores.get(candidate.record_id, 0.0) + (
                1.0 / (rank_constant + rank)
            )

    fused = [
        HybridSearchResult(
            record_id=record_id,
            text=candidates[record_id].text,
            metadata=candidates[record_id].metadata,
            score=score,
        )
        for record_id, score in scores.items()
    ]
    fused.sort(key=lambda result: (-result.score, result.record_id))
    return fused[:limit]


class HybridRetriever:
    """Coordinate BM25 and semantic indexing, filtering, and rank fusion."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        bm25_index: Optional[BM25Index] = None,
        candidate_limit: int = 20,
        rank_constant: int = 60,
        reranker: Optional[CandidateReranker] = None,
        reranker_enabled: Optional[bool] = None,
    ) -> None:
        if candidate_limit < 1:
            raise ValueError("Candidate limit must be at least 1.")
        if rank_constant < 1:
            raise ValueError("RRF rank_constant must be at least 1.")
        self.vector_store = vector_store
        self.bm25_index = bm25_index or BM25Index()
        self.candidate_limit = candidate_limit
        self.rank_constant = rank_constant
        self.reranker = reranker
        self.reranker_enabled = (
            settings.reranker_enabled
            if reranker_enabled is None
            else reranker_enabled
        )
        if self.reranker_enabled and self.reranker is None:
            raise ValueError(
                "Reranking is enabled, but no separate reranker implementation is configured."
            )

    def index_records(self, records: Sequence[FinancialRecord]) -> int:
        """Index one document in both retrieval systems."""
        vector_count = self.vector_store.index_records(records)
        keyword_count = self.bm25_index.index_records(records)
        if vector_count != keyword_count:
            raise RuntimeError(
                "Semantic and BM25 indexes accepted different record counts; "
                "retry indexing after checking both stores."
            )
        return vector_count

    def delete_document(self, document_id: str) -> None:
        """Delete a document from both retrieval systems."""
        self.vector_store.delete_document(document_id)
        self.bm25_index.delete_document(document_id)

    def rebuild_bm25(self) -> None:
        """Rebuild the in-memory BM25 model from its indexed document records."""
        self.bm25_index.rebuild()

    def load_processed_directory(self, processed_dir: Path) -> int:
        """Restore BM25 state and index any processed documents missing from ChromaDB."""
        records = self.bm25_index.load_processed_directory(processed_dir)
        records_by_document: Dict[str, List[FinancialRecord]] = {}
        for record in records:
            records_by_document.setdefault(record.document_id, []).append(record)
        for document_id, document_records in records_by_document.items():
            if self.vector_store.document_is_current(document_records):
                continue
            self.vector_store.index_records(document_records)
        return len(records)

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
    ) -> List[HybridSearchResult]:
        """Retrieve semantic and lexical candidates, then merge them with RRF."""
        if limit < 1:
            raise ValueError("Search limit must be at least 1.")
        candidate_limit = max(limit, self.candidate_limit)
        filters = {
            "bank": bank,
            "category": category,
            "channel": channel,
            "document_id": document_id,
            "effective_date": effective_date,
            "effective_date_from": effective_date_from,
            "effective_date_to": effective_date_to,
            "source_updated_date": source_updated_date,
            "source_updated_date_from": source_updated_date_from,
            "source_updated_date_to": source_updated_date_to,
        }
        semantic_results = self.vector_store.search(
            query,
            limit=candidate_limit,
            **filters,
        )
        keyword_results = self.bm25_index.search(
            expand_bm25_query(query),
            limit=candidate_limit,
            **filters,
        )
        fusion_limit = candidate_limit if self.reranker_enabled else limit
        fused_results = reciprocal_rank_fusion(
            [semantic_results, keyword_results],
            limit=fusion_limit,
            rank_constant=self.rank_constant,
        )
        if not self.reranker_enabled:
            return fused_results

        if self.reranker is None:
            raise RuntimeError("Reranker configuration changed after retriever initialization.")
        reranker_scores = self.reranker.score(query, fused_results)
        candidate_ids = {candidate.record_id for candidate in fused_results}
        if set(reranker_scores) != candidate_ids:
            raise ValueError("Reranker must return exactly one score for every candidate.")
        if any(not math.isfinite(score) for score in reranker_scores.values()):
            raise ValueError("Reranker scores must be finite numbers.")

        reranked_results = [
            replace(candidate, reranker_score=float(reranker_scores[candidate.record_id]))
            for candidate in fused_results
        ]
        reranked_results.sort(
            key=lambda result: (
                -reranker_scores[result.record_id],
                -result.score,
                result.record_id,
            )
        )
        return reranked_results[:limit]
