from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.ingestion.schemas import FinancialRecord
from app.main import app
from app.retrieval.hybrid_retriever import HybridSearchResult
from app.services.answer_service import DeterministicAnswerService
from app.services.comparison_service import FeeComparisonService


class StubRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, limit, **filters):
        self.calls.append((query, limit, filters))
        return self.results


class StubDocumentManager:
    def __init__(self, raw_dir: Path):
        self.raw_dir = raw_dir
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.entries = []
        self.ingest_result = {
            "status": "ingested",
            "document_id": "akbank_v1_12345678",
            "record_count": 3,
        }
        self.ingest_args = None
        self.delete_calls = []

    def ingest_pdf(self, *args):
        self.ingest_args = args
        return self.ingest_result

    def load_registry(self):
        return self.entries

    def delete_document(self, document_id, delete_raw_file=False):
        self.delete_calls.append((document_id, delete_raw_file))
        return document_id == "known-document"


def _result(
    bank: str = "Akbank",
    *,
    fee: str = "1.00",
    document_id: str = "akbank_v1_12345678",
    description: str = "EFT transfer fee",
    channel: str = "Internet",
) -> HybridSearchResult:
    record = FinancialRecord(
        bank=bank,
        category="EFT",
        transaction_type="EFT transfer",
        channel=channel,
        description=description,
        fee=Decimal(fee),
        currency="TRY",
        document_id=document_id,
        filename=f"{bank.lower()}-tariff.pdf",
        page=4,
        effective_date="2025-01-01",
        raw_text=f"EFT transfer fee {fee} TRY",
    )
    return HybridSearchResult(
        record_id=f"{document_id}_0",
        text=record.raw_text,
        metadata=record.model_dump(mode="json"),
        score=0.25,
    )


@pytest.fixture(scope="module")
def client():
    @asynccontextmanager
    async def empty_lifespan(application):
        application.state.api_test_mode = True
        yield

    with patch("app.main.settings.max_upload_size_mb", 1), patch.object(
        app.router,
        "lifespan_context",
        empty_lifespan,
    ):
        with TestClient(app) as test_client:
            yield test_client


@pytest.fixture
def api_state(client, tmp_path):
    retriever = StubRetriever(
        [
            _result(),
            _result(
                "Garanti BBVA",
                fee="2.00",
                document_id="garanti_v1_87654321",
            ),
        ]
    )
    manager = StubDocumentManager(tmp_path / "uploads")
    client.app.state.hybrid_retriever = retriever
    client.app.state.answer_service = DeterministicAnswerService(retriever)
    client.app.state.comparison_service = FeeComparisonService(retriever)
    client.app.state.document_manager = manager
    return retriever, manager


def test_search_returns_ranked_records_and_source(client, api_state):
    retriever, _ = api_state

    response = client.post(
        "/search",
        json={
            "query": "EFT fee",
            "bank": "Akbank",
            "category": "EFT",
            "limit": 2,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["results"][0]["rank"] == 1
    assert body["results"][0]["record"]["fee"] == "1.00"
    assert body["results"][0]["record"]["source"]["page"] == 4
    assert body["duration_ms"] >= 0
    assert retriever.calls[-1][2]["bank"] == "Akbank"


def test_search_with_amount_returns_only_matching_channel_and_fee_tier(client, api_state):
    retriever, _ = api_state
    retriever.results = [
        _result(
            description="4.3.1.1.2 8.300,01 - 399.000 TL arası",
            fee="15.96",
            channel="Mobile",
        ),
        _result(
            description="4.3.1.1.1 8.300 TL ve Altı",
            fee="7.97",
            channel="Mobile",
        ),
        _result(
            description="4.3.1.2.1 8.300 TL ve Altı",
            fee="27.84",
            channel="ATM",
        ),
    ]

    response = client.post(
        "/search",
        json={"query": "Akbank mobil EFT 8.000 TL", "bank": "Akbank", "limit": 5},
    )

    assert response.status_code == 200
    body = response.json()
    assert len(body["results"]) == 1
    assert body["results"][0]["record"]["description"] == "4.3.1.1.1 8.300 TL ve Altı"
    assert body["results"][0]["record"]["fee"] == "7.97"
    assert retriever.calls[-1][1] == 50
    assert retriever.calls[-1][2]["channel"] == "Mobile"


def test_ask_returns_deterministic_answer_with_citation(client, api_state):
    retriever, _ = api_state

    response = client.post(
        "/ask",
        json={"query": "Akbank EFT ücreti", "bank": "Akbank", "category": "EFT"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["fee"] == "1.00"
    assert body["sources"][0]["page"] == 4
    assert body["duration_ms"] >= 0
    assert retriever.calls[0][2]["bank"] == "Akbank"


def test_ask_returns_needs_clarification_for_unspecified_fee_tier(client, api_state):
    retriever, _ = api_state
    retriever.results = [
        _result(description="4.3.1.1.1 8.300 TL ve Altı"),
        _result(fee="2.00", description="4.3.1.1.2 8.300,01 - 399.000 TL arası"),
        _result(fee="3.00", description="4.3.1.1.3 399.000 TL üstü"),
    ]

    response = client.post(
        "/ask",
        json={"query": "Akbank EFT ücreti ne kadar?", "bank": "Akbank", "category": "EFT"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "needs_clarification"
    assert "transfer tutarını belirtin" in body["answer"]


def test_compare_returns_comparable_bank_evidence(client, api_state):
    retriever, _ = api_state

    response = client.post(
        "/compare",
        json={
            "query": "EFT transfer fee",
            "banks": ["Akbank", "Garanti"],
            "category": "EFT",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "comparable"
    assert body["comparisons"][0]["fee_difference"] == "1.00"
    assert body["duration_ms"] >= 0
    assert len(retriever.calls) == 2


def test_request_validation_uses_standard_error_shape(client):
    response = client.post(
        "/search",
        json={"query": "EFT", "bank": "Unknown bank", "limit": 0},
    )

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"
    assert "details" in response.json()


def test_ingest_sanitizes_filename_and_keeps_successful_pdf(client, api_state):
    _, manager = api_state

    response = client.post(
        "/ingest",
        files={"file": ("..\\..\\fee tariff.pdf", b"%PDF-1.7\ncontent", "application/pdf")},
        data={"bank_name": "Akbank", "document_version": "v2"},
    )

    assert response.status_code == 201
    uploaded_path = manager.ingest_args[0]
    assert uploaded_path.parent == manager.raw_dir
    assert uploaded_path.name.endswith("_fee_tariff.pdf")
    assert uploaded_path.read_bytes().startswith(b"%PDF-")


def test_duplicate_ingest_removes_temporary_upload(client, api_state):
    _, manager = api_state
    manager.ingest_result = {
        "status": "duplicate",
        "document_id": "akbank_v1_12345678",
        "record_count": 0,
    }

    response = client.post(
        "/ingest",
        files={"file": ("tariff.pdf", b"%PDF-1.7\nduplicate", "application/pdf")},
        data={"bank_name": "Akbank"},
    )

    assert response.status_code == 200
    assert not manager.ingest_args[0].exists()


@pytest.mark.parametrize(
    ("filename", "content", "expected_status"),
    [
        ("tariff.txt", b"%PDF-1.7\ncontent", 415),
        ("tariff.pdf", b"not a pdf", 415),
        ("tariff.pdf", b"%PDF-" + b"x" * (1024 * 1024), 413),
    ],
)
def test_ingest_rejects_invalid_file_type_or_size(
    client,
    api_state,
    filename,
    content,
    expected_status,
):
    _, manager = api_state

    response = client.post(
        "/ingest",
        files={"file": (filename, content, "application/pdf")},
        data={"bank_name": "Akbank"},
    )

    assert response.status_code == expected_status
    assert manager.ingest_args is None


def test_banks_documents_and_delete_endpoints(client, api_state):
    _, manager = api_state
    manager.entries = [
        {
            "document_id": "known-document",
            "bank_name": "Akbank",
            "filename": "tariff.pdf",
            "document_version": "v1",
            "record_count": 2,
            "raw_path": "private/path/to/tariff.pdf",
        }
    ]

    banks_response = client.get("/banks")
    documents_response = client.get("/documents")
    delete_response = client.delete("/documents/known-document")
    missing_response = client.delete("/documents/unknown-document")

    assert banks_response.status_code == 200
    assert "Akbank" in banks_response.json()["banks"]
    assert documents_response.status_code == 200
    assert documents_response.json()["documents"][0]["record_count"] == 2
    assert "raw_path" not in documents_response.text
    assert delete_response.status_code == 204
    assert manager.delete_calls == [
        ("known-document", True),
        ("unknown-document", True),
    ]
    assert missing_response.status_code == 404


def test_swagger_openapi_includes_phase_endpoints(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    paths = response.json()["paths"]
    assert {
        "/search",
        "/ask",
        "/compare",
        "/ingest",
        "/banks",
        "/documents",
        "/documents/{document_id}",
        "/health",
    }.issubset(paths)
