from math import isclose
import json
from pathlib import Path
from typing import Dict, List, Sequence

import pytest

from app.ingestion.schemas import FinancialRecord
from app.retrieval.bm25_index import BM25Index, BM25SearchResult
from app.retrieval.hybrid_retriever import (
    HybridRetriever,
    HybridSearchResult,
    reciprocal_rank_fusion,
)
from app.retrieval.vector_store import ChromaVectorStore


class StubReranker:
    def __init__(self):
        self.calls = 0

    def score(
        self,
        query: str,
        candidates: Sequence[HybridSearchResult],
    ) -> Dict[str, float]:
        self.calls += 1
        assert query == "FAST"
        return {
            candidate.record_id: float(candidate.metadata["bank"] == "Garanti BBVA")
            for candidate in candidates
        }


class DirectionalEmbeddingService:
    model_name = "directional-test-model"
    embedding_dimension = 2

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [
            [1.0, 0.0] if "FAST" in text else [0.0, 1.0]
            for text in texts
        ]

    def embed_query(self, query: str) -> List[float]:
        return [0.0, 1.0] if "FAST" in query else [1.0, 0.0]


def make_record(
    document_id: str,
    bank: str,
    description: str,
    page: int = 1,
) -> FinancialRecord:
    return FinancialRecord(
        bank=bank,
        category="FAST" if "FAST" in description else "EFT",
        description=description,
        document_id=document_id,
        filename=f"{bank.lower()}-tarife.pdf",
        channel="Mobile",
        page=page,
        effective_date="2026-01-01",
        source_updated_date="2026-01-15",
        raw_text=description,
    )


def test_bm25_search_filters_and_replaces_document_records():
    index = BM25Index()
    index.index_records(
        [make_record("akbank_v1", "Akbank", "FAST anlık para transferi")]
    )
    index.index_records(
        [make_record("garanti_v1", "Garanti BBVA", "FAST para transferi komisyonu")]
    )

    results = index.search(
        "FAST transferi",
        bank="Akbank",
        category="FAST",
        channel="Mobile",
        document_id="akbank_v1",
        effective_date_from="2026-01-01",
        effective_date_to="2026-12-31",
    )
    assert [result.record_id for result in results] == ["akbank_v1_0"]
    assert results[0].metadata["filename"] == "akbank-tarife.pdf"

    index.index_records(
        [make_record("akbank_v1", "Akbank", "Havale işlem ücreti")]
    )
    assert index.search("FAST", bank="Akbank") == []
    assert index.delete_document("akbank_v1") == 1


def test_bm25_searches_normalized_bank_category_and_channel_metadata():
    index = BM25Index()
    index.index_records(
        [
            make_record(
                "akbank_v1",
                "Akbank",
                "4.3.1.1.1 8.300 TL ve Altı",
            )
        ]
    )

    results = index.search(
        "Akbank mobil EFT ücreti",
        bank="Akbank",
        category="EFT",
        channel="Mobile",
    )

    assert [result.record_id for result in results] == ["akbank_v1_0"]


def test_reciprocal_rank_fusion_is_deterministic_and_deduplicates():
    first = BM25SearchResult("first", "first text", {"page": 1}, 100.0)
    second = BM25SearchResult("second", "second text", {"page": 2}, 50.0)
    third = BM25SearchResult("third", "third text", {"page": 3}, 25.0)
    rankings = [[first, second, first], [second, third]]

    fused = reciprocal_rank_fusion(rankings, limit=3, rank_constant=60)

    assert [result.record_id for result in fused] == ["second", "first", "third"]
    assert isclose(fused[0].score, (1 / 61) + (1 / 62))
    assert reciprocal_rank_fusion(rankings, limit=3, rank_constant=60) == fused


def test_hybrid_retriever_fuses_semantic_and_keyword_results(tmp_path: Path):
    vector_store = ChromaVectorStore(
        embedding_service=DirectionalEmbeddingService(),
        persist_directory=tmp_path,
    )
    retriever = HybridRetriever(vector_store, candidate_limit=2)
    retriever.index_records(
        [make_record("akbank_v1", "Akbank", "FAST anlık para transferi", page=4)]
    )
    retriever.index_records(
        [make_record("garanti_v1", "Garanti BBVA", "Dijital işlem ücreti", page=7)]
    )

    results = retriever.search("FAST", limit=2)

    assert {result.record_id for result in results} == {"akbank_v1_0", "garanti_v1_0"}
    assert results[0].record_id == "akbank_v1_0"
    assert results[0].metadata["page"] == 4
    assert results[0].score > 0
    assert all(result.reranker_score is None for result in results)

    filtered_results = retriever.search("FAST", limit=2, bank="Garanti BBVA")
    assert [result.record_id for result in filtered_results] == ["garanti_v1_0"]

    date_filtered_results = retriever.search(
        "FAST",
        limit=2,
        source_updated_date_from="2026-01-15",
        source_updated_date_to="2026-01-15",
    )
    assert {result.record_id for result in date_filtered_results} == {
        "akbank_v1_0",
        "garanti_v1_0",
    }


def test_hybrid_retriever_restores_bm25_and_backfills_vector_store(tmp_path: Path):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    record = make_record("akbank_v1", "Akbank", "FAST anlık para transferi")
    (processed_dir / "akbank_v1.json").write_text(
        json.dumps(
            [{"record_id": "akbank_v1_0", **record.model_dump(mode="json")}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    vector_store = ChromaVectorStore(
        embedding_service=DirectionalEmbeddingService(),
        persist_directory=tmp_path / "db",
    )
    retriever = HybridRetriever(vector_store)

    assert retriever.load_processed_directory(processed_dir) == 1
    results = retriever.search("FAST")

    assert [result.record_id for result in results] == ["akbank_v1_0"]
    assert results[0].metadata["bank"] == "Akbank"


def test_hybrid_retriever_reindexes_changed_record_text(tmp_path: Path):
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    old_record = make_record("akbank_v1", "Akbank", "8.300 TL ve Altı")
    vector_store = ChromaVectorStore(
        embedding_service=DirectionalEmbeddingService(),
        persist_directory=tmp_path / "db",
    )
    vector_store.index_records([old_record])

    current_record = old_record.model_copy(
        update={
            "description": "8.300 TL ve Altı EFT",
            "raw_text": "8.300 TL ve Altı EFT",
        }
    )
    (processed_dir / "akbank_v1.json").write_text(
        json.dumps(
            [{"record_id": "akbank_v1_0", **current_record.model_dump(mode="json")}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    retriever = HybridRetriever(vector_store)

    retriever.load_processed_directory(processed_dir)

    results = vector_store.search("EFT", bank="Akbank")
    assert len(results) == 1
    assert results[0].text == (
        "Akbank EFT Mobile mobil mobile cep\n8.300 TL ve Altı EFT"
    )


def test_optional_reranker_runs_only_when_enabled(tmp_path: Path):
    vector_store = ChromaVectorStore(
        embedding_service=DirectionalEmbeddingService(),
        persist_directory=tmp_path,
    )
    reranker = StubReranker()
    retriever = HybridRetriever(
        vector_store,
        candidate_limit=2,
        reranker=reranker,
        reranker_enabled=True,
    )
    retriever.index_records(
        [make_record("akbank_v1", "Akbank", "FAST anlık para transferi")]
    )
    retriever.index_records(
        [make_record("garanti_v1", "Garanti BBVA", "FAST transfer ücreti")]
    )

    results = retriever.search("FAST", limit=1)

    assert reranker.calls == 1
    assert results[0].record_id == "garanti_v1_0"
    assert results[0].reranker_score == 1.0
    assert results[0].score > 0


def test_enabled_reranking_requires_a_separate_reranker(tmp_path: Path):
    vector_store = ChromaVectorStore(
        embedding_service=DirectionalEmbeddingService(),
        persist_directory=tmp_path,
    )
    with pytest.raises(ValueError, match="no separate reranker"):
        HybridRetriever(
            vector_store=vector_store,
            reranker_enabled=True,
        )
