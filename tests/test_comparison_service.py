from decimal import Decimal
from typing import Dict, List, Optional

import pytest

from app.ingestion.schemas import FinancialRecord
from app.retrieval.hybrid_retriever import HybridSearchResult
from app.retrieval.record_utils import record_metadata, record_text
from app.services.comparison_service import FeeComparisonService


class StaticRetriever:
    def __init__(self, results_by_bank: Dict[str, List[HybridSearchResult]]):
        self.results_by_bank = results_by_bank
        self.calls: List[Dict[str, Optional[str]]] = []

    def search(
        self,
        query: str,
        limit: int,
        *,
        bank: Optional[str] = None,
        category: Optional[str] = None,
        channel: Optional[str] = None,
        effective_date: Optional[str] = None,
        document_id: Optional[str] = None,
    ) -> List[HybridSearchResult]:
        self.calls.append(
            {
                "bank": bank,
                "category": category,
                "channel": channel,
                "effective_date": effective_date,
                "document_id": document_id,
            }
        )
        return self.results_by_bank.get(bank or "", [])[:limit]


def make_record(
    bank: str,
    *,
    document_id: Optional[str] = None,
    description: str = "Mobil EFT işlem ücreti",
    category: str = "EFT",
    channel: Optional[str] = "Mobile",
    transaction_type: Optional[str] = "Giden EFT",
    fee: Optional[Decimal] = Decimal("10.00"),
    percentage_fee: Optional[Decimal] = None,
    currency: Optional[str] = "TRY",
    effective_date: Optional[str] = "2026-01-01",
    conditions: Optional[str] = "İşlem başına alınır.",
    page: int = 1,
) -> FinancialRecord:
    return FinancialRecord(
        bank=bank,
        category=category,
        channel=channel,
        transaction_type=transaction_type,
        description=description,
        fee=fee,
        percentage_fee=percentage_fee,
        currency=currency,
        document_id=document_id or f"{bank.lower().replace(' ', '_')}_v1",
        filename=f"{bank.lower().replace(' ', '_')}-tarife.pdf",
        page=page,
        effective_date=effective_date,
        conditions=conditions,
        raw_text=description,
    )


def as_result(record: FinancialRecord, score: float = 0.03) -> HybridSearchResult:
    return HybridSearchResult(
        record_id=f"{record.document_id}_{record.page}",
        text=record_text(record),
        metadata=record_metadata(record),
        score=score,
    )


def test_comparison_uses_decimal_and_returns_both_sources():
    akbank = make_record("Akbank", fee=Decimal("10.25"), page=4)
    garanti = make_record("Garanti BBVA", fee=Decimal("12.75"), page=8)
    retriever = StaticRetriever(
        {
            "Akbank": [as_result(akbank)],
            "Garanti BBVA": [as_result(garanti)],
        }
    )
    service = FeeComparisonService(retriever)

    result = service.compare(
        "Mobil EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
        channel="mobile",
    )

    assert result.status == "comparable"
    assert result.banks[0].source.page == 4
    assert result.banks[1].source.page == 8
    assert result.comparisons[0].fee_difference == Decimal("2.50")
    assert result.comparisons[0].currency == "TRY"
    assert retriever.calls[0]["bank"] == "Akbank"
    assert retriever.calls[1]["bank"] == "Garanti BBVA"
    assert retriever.calls[0]["channel"] == "Mobile"


def test_different_or_unknown_effective_dates_are_not_compared():
    akbank = make_record("Akbank", effective_date="2026-01-01")
    garanti = make_record("Garanti BBVA", effective_date="2026-02-01")
    service = FeeComparisonService(
        StaticRetriever(
            {
                "Akbank": [as_result(akbank)],
                "Garanti BBVA": [as_result(garanti)],
            }
        )
    )

    result = service.compare(
        "Mobil EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
    )

    assert result.status == "not_comparable"
    assert result.comparisons[0].fee_difference is None
    assert "yürürlük tarihleri farklı" in result.comparisons[0].reason


def test_missing_effective_date_is_not_inferred_from_source_updated_date():
    akbank = make_record("Akbank", effective_date=None)
    garanti = make_record("Garanti BBVA", effective_date=None)
    service = FeeComparisonService(
        StaticRetriever(
            {
                "Akbank": [as_result(akbank)],
                "Garanti BBVA": [as_result(garanti)],
            }
        )
    )

    result = service.compare(
        "Mobil EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
    )

    assert result.comparisons[0].status == "not_comparable"
    assert result.comparisons[0].fee_difference is None
    assert "Yürürlük tarihleri doğrulanamadı" in result.comparisons[0].reason


def test_incompatible_conditions_currencies_or_fee_shapes_are_not_compared():
    scenarios = [
        (
            make_record("Akbank", conditions="İşlem başına alınır."),
            make_record("Garanti BBVA", conditions="Aylık tahsil edilir."),
            "koşulları",
        ),
        (
            make_record("Akbank", currency="TRY"),
            make_record("Garanti BBVA", currency="USD"),
            "para birimleri",
        ),
        (
            make_record("Akbank", fee=Decimal("10.00")),
            make_record("Garanti BBVA", fee=None, percentage_fee=Decimal("0.5")),
            "yapıları",
        ),
        (
            make_record("Akbank", transaction_type="Giden EFT"),
            make_record("Garanti BBVA", transaction_type="Gelen EFT"),
            "İşlem türleri",
        ),
    ]

    for akbank, garanti, reason in scenarios:
        service = FeeComparisonService(
            StaticRetriever(
                {
                    "Akbank": [as_result(akbank)],
                    "Garanti BBVA": [as_result(garanti)],
                }
            )
        )
        result = service.compare(
            "Mobil EFT ücreti",
            ["Akbank", "Garanti BBVA"],
            category="EFT",
            channel="Mobile",
        )

        assert result.status == "not_comparable"
        assert result.comparisons[0].fee_difference is None
        assert reason.casefold() in result.comparisons[0].reason.casefold()


def test_missing_bank_record_is_reported_without_treating_it_as_zero():
    akbank = make_record("Akbank")
    service = FeeComparisonService(StaticRetriever({"Akbank": [as_result(akbank)]}))

    result = service.compare(
        "Mobil EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
    )

    assert result.status == "partially_comparable"
    assert result.banks[1].status == "not_found"
    assert result.comparisons[0].fee_difference is None


def test_comparison_never_mixes_tariff_versions_for_one_bank():
    newest = make_record("Akbank", document_id="akbank_v2", fee=Decimal("12.00"), page=9)
    older = make_record("Akbank", document_id="akbank_v1", fee=Decimal("8.00"), page=2)
    garanti = make_record("Garanti BBVA", fee=Decimal("15.00"))
    service = FeeComparisonService(
        StaticRetriever(
            {
                "Akbank": [as_result(newest, 0.05), as_result(older, 0.04)],
                "Garanti BBVA": [as_result(garanti)],
            }
        )
    )

    result = service.compare(
        "Mobil EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
        effective_date="01.01.2026",
    )

    assert result.banks[0].source.document_id == "akbank_v2"
    assert result.banks[0].source.page == 9
    assert service.retriever.calls[0]["effective_date"] == "2026-01-01"


def test_multiple_currencies_are_ambiguous_without_currency_filter():
    akbank_try = make_record("Akbank", currency="TRY")
    akbank_usd = make_record("Akbank", currency="USD", page=2)
    garanti_try = make_record("Garanti BBVA", currency="TRY")
    service = FeeComparisonService(
        StaticRetriever(
            {
                "Akbank": [as_result(akbank_try), as_result(akbank_usd)],
                "Garanti BBVA": [as_result(garanti_try)],
            }
        )
    )

    result = service.compare(
        "Mobil EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
    )

    assert result.banks[0].status == "ambiguous"
    assert result.status == "partially_comparable"
    assert result.comparisons[0].fee_difference is None


def test_comparison_requires_two_distinct_banks_and_category():
    service = FeeComparisonService(StaticRetriever({}))

    with pytest.raises(ValueError, match="At least two"):
        service.compare("EFT", ["Akbank"], category="EFT")
    with pytest.raises(ValueError, match="unique"):
        service.compare("EFT", ["Akbank", "akbank"], category="EFT")
