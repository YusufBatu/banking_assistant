from pathlib import Path
from typing import List

import pytest

from app.ingestion.schemas import FinancialRecord
from app.retrieval.vector_store import ChromaVectorStore


class FakeEmbeddingService:
    model_name = "test-embedding-model"
    embedding_dimension = 3

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[float(index + 1), 0.0, 0.0] for index, _ in enumerate(texts)]

    def embed_query(self, query: str) -> List[float]:
        return [float(len(query)), 0.0, 0.0]


class DifferentEmbeddingService(FakeEmbeddingService):
    model_name = "different-test-model"


def make_record(
    document_id: str,
    bank: str,
    effective_date: str,
    description: str,
) -> FinancialRecord:
    return FinancialRecord(
        bank=bank,
        category="EFT",
        channel="Mobile",
        description=description,
        fee="10.50",
        currency="TRY",
        document_id=document_id,
        filename=f"{bank.lower()}-tarife.pdf",
        page=2,
        effective_date=effective_date,
        record_type="table_row",
        raw_text=f"{description} | 10,50 TL",
    )


def test_persistent_index_search_filters_and_returns_source(tmp_path: Path):
    store = ChromaVectorStore(
        embedding_service=FakeEmbeddingService(),
        persist_directory=tmp_path,
    )
    store.index_records(
        [make_record("akbank_2026", "Akbank", "2026-01-01", "Mobil EFT ücreti")]
    )
    store.index_records(
        [make_record("garanti_2026", "Garanti BBVA", "2026-06-01", "Mobil EFT masrafı")]
    )

    reopened_store = ChromaVectorStore(
        embedding_service=FakeEmbeddingService(),
        persist_directory=tmp_path,
    )
    results = reopened_store.search(
        "Mobil EFT ücreti",
        bank="Akbank",
        category="EFT",
        effective_date_from="2026-01-01",
        effective_date_to="2026-03-01",
        channel="Mobile",
        document_id="akbank_2026",
    )

    assert len(results) == 1
    assert results[0].metadata["bank"] == "Akbank"
    assert results[0].metadata["filename"] == "akbank-tarife.pdf"
    assert results[0].metadata["page"] == 2
    assert results[0].metadata["fee"] == "10.50"
    assert results[0].text == (
        "Akbank EFT Mobile mobil mobile cep\nMobil EFT ücreti | 10,50 TL"
    )


def test_reindexing_document_removes_stale_records(tmp_path: Path):
    store = ChromaVectorStore(
        embedding_service=FakeEmbeddingService(),
        persist_directory=tmp_path,
    )
    records = [
        make_record("akbank_2026", "Akbank", "2026-01-01", "Mobil EFT ücreti"),
        make_record("akbank_2026", "Akbank", "2026-01-01", "Şube EFT ücreti"),
    ]

    assert store.index_records(records) == 2
    assert store.index_records(records[:1]) == 1
    assert store.delete_document("akbank_2026") == 1
    assert store.delete_document("akbank_2026") == 0


def test_search_rejects_invalid_query_and_dates(tmp_path: Path):
    store = ChromaVectorStore(
        embedding_service=FakeEmbeddingService(),
        persist_directory=tmp_path,
    )

    with pytest.raises(ValueError, match="Query text"):
        store.search(" ")
    with pytest.raises(ValueError, match="ISO date"):
        store.search("EFT", effective_date="01.01.2026")


def test_collection_rejects_a_different_embedding_model(tmp_path: Path):
    store = ChromaVectorStore(
        embedding_service=FakeEmbeddingService(),
        persist_directory=tmp_path,
    )
    store.index_records(
        [make_record("akbank_2026", "Akbank", "2026-01-01", "Mobil EFT ücreti")]
    )

    incompatible_store = ChromaVectorStore(
        embedding_service=DifferentEmbeddingService(),
        persist_directory=tmp_path,
    )
    with pytest.raises(ValueError, match="incompatible embedding_model_name"):
        incompatible_store.search("EFT")
