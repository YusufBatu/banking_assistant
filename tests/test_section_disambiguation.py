from decimal import Decimal
from typing import Any, Dict, List, Optional

from app.evaluation.models import BenchmarkCase, BenchmarkDataset, BenchmarkSource, ExpectedFinancialRecord
from app.evaluation.runner import evaluate
from app.ingestion.schemas import FinancialRecord
from app.ingestion.table_extractor import _heading_code, _section_context, _update_heading_stack
from app.retrieval.hybrid_retriever import HybridSearchResult
from app.services.answer_service import DeterministicAnswerService
from app.services.comparison_service import FeeComparisonService
from app.services.tariff_matching import expand_bm25_query


def _make_record(
    *,
    bank: str = "Akbank",
    category: str = "Other Banking Fees",
    channel: Optional[str] = None,
    description: str = "1.1.1.1 Kredi Tahsis",
    section_path: Optional[str] = None,
    fee: Optional[Decimal] = None,
    percentage_fee: Optional[Decimal] = Decimal("0.20"),
    page: int = 1,
) -> FinancialRecord:
    return FinancialRecord(
        bank=bank,
        category=category,
        channel=channel,
        section_path=section_path,
        description=description,
        fee=fee,
        currency="TRY" if fee is not None else None,
        percentage_fee=percentage_fee,
        document_id="doc_v1",
        filename="tariff.pdf",
        page=page,
        effective_date="2026-01-01",
        raw_text=description,
    )


def _as_result(record: FinancialRecord, record_id: str) -> HybridSearchResult:
    return HybridSearchResult(
        record_id=record_id,
        text=record.raw_text,
        metadata=record.model_dump(mode="python"),
        score=1.0,
    )


class _StaticRetriever:
    def __init__(self, results: List[HybridSearchResult]) -> None:
        self._results = results

    def search(self, query: str, limit: int = 5, **filters: Any) -> List[HybridSearchResult]:
        bank = filters.get("bank")
        matched = [r for r in self._results if bank is None or r.metadata.get("bank") == bank]
        return matched[:limit]


def test_section_path_heading_stack_and_backward_compat():
    stack: List[tuple[Optional[str], str]] = []
    _update_heading_stack(stack, "Elektronik Fon Transferi (EFT) Ücreti", "3.3.1")
    _update_heading_stack(stack, "Mobil Bankacılık ve İnternet Bankacılığı", "3.3.1.1")
    title, path = _section_context(stack, "3.3.1.1.1")
    assert title == "Mobil Bankacılık ve İnternet Bankacılığı"
    assert path == "Elektronik Fon Transferi (EFT) Ücreti > Mobil Bankacılık ve İnternet Bankacılığı"
    assert _heading_code("8.300 TL ve altı") is None

    legacy = FinancialRecord(
        bank="Akbank",
        description="EFT",
        document_id="doc_v1",
        filename="tariff.pdf",
        page=1,
        raw_text="EFT 10 TL",
    )
    assert legacy.section_path is None
    assert legacy.section_title is None


def test_expand_bm25_query_adds_distinctive_terms():
    expanded = expand_bm25_query("Kredi kartı ile gönderilen uluslararası transfer")
    assert "giden" in expanded
    assert "gönderilen" in expanded


def test_same_label_different_fees_returns_needs_clarification_and_ambiguous_compare():
    r1 = _make_record(
        category="EFT",
        description="4.3.1.1.1 EFT Ücreti",
        section_path="EFT > Mobil Bankacılık ve İnternet Bankacılığı",
        fee=Decimal("7.97"),
        percentage_fee=None,
        page=14,
    )
    r2 = _make_record(
        category="EFT",
        description="4.3.1.3.1 EFT Ücreti",
        section_path="EFT > Diğer Kanallar",
        fee=Decimal("39.87"),
        percentage_fee=None,
        page=15,
    )
    retriever = _StaticRetriever([_as_result(r1, "doc_v1_47"), _as_result(r2, "doc_v1_53")])

    ans = DeterministicAnswerService(retriever).answer("Akbank EFT ücreti ne kadar?")
    assert ans.status == "needs_clarification"
    assert "EFT > Mobil Bankacılık ve İnternet Bankacılığı" in ans.answer
    assert "EFT > Diğer Kanallar" in ans.answer

    r_other = _make_record(
        bank="Garanti BBVA",
        category="EFT",
        description="3.3.1.1.1 EFT Ücreti",
        section_path="EFT > Mobil",
        fee=Decimal("7.97"),
        percentage_fee=None,
    )
    cmp_resp = FeeComparisonService(
        _StaticRetriever([_as_result(r1, "doc_v1_47"), _as_result(r2, "doc_v1_53"), _as_result(r_other, "ga_45")])
    ).compare("EFT ücreti", ["Akbank", "Garanti BBVA"], category="EFT")
    assert cmp_resp.status != "comparable"
    assert cmp_resp.banks[0].status == "ambiguous"
    assert cmp_resp.comparisons[0].status == "not_comparable"
    assert cmp_resp.comparisons[0].fee_difference is None


def test_evaluation_counts_needs_clarification_as_failed():
    rec = _make_record(description="1.1.1.1 Kredi Tahsis", percentage_fee=Decimal("0.20"))
    dataset = BenchmarkDataset(
        version=2,
        sources=[
            BenchmarkSource(
                document_id="doc_v1",
                bank="Akbank",
                filename="tariff.pdf",
                sha256="0" * 64,
            )
        ],
        cases=[
            BenchmarkCase(
                case_id="c1",
                query="Akbank kredi tahsis",
                kind="single",
                category="Other Banking Fees",
                expected_records=[
                    ExpectedFinancialRecord(
                        record_id="doc_v1_0",
                        bank="Akbank",
                        category="Other Banking Fees",
                        document_id="doc_v1",
                        page=1,
                        description="1.1.1.1 Kredi Tahsis",
                        percentage_fee=Decimal("0.20"),
                    )
                ],
            )
        ],
    )

    class _ClarifyAnswerer:
        def answer(self, query: str) -> Any:
            return type("Resp", (), {"status": "needs_clarification"})()

    report = evaluate(
        dataset,
        _StaticRetriever([_as_result(rec, "doc_v1_0")]),
        experiment="bilge-hybrid-v2",
        answerer=_ClarifyAnswerer(),
    )
    assert report.metrics.structured_record_accuracy == 0.0
    assert report.metrics.answerable_clarification_count == 1
    assert report.metrics.needs_clarification_rate == 1.0
