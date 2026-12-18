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
    minimum_fee: Optional[Decimal] = None,
    maximum_fee: Optional[Decimal] = None,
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
        minimum_fee=minimum_fee,
        maximum_fee=maximum_fee,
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


def test_comparison_preserves_amounts_when_removing_section_numbers():
    akbank = make_record(
        "Akbank",
        description="4.3.1.1.1 8.300 TL ve Altı",
        transaction_type=None,
    )
    garanti = make_record(
        "Garanti BBVA",
        description="8.300 TL ve altı",
        transaction_type=None,
    )
    service = FeeComparisonService(
        StaticRetriever(
            {
                "Akbank": [as_result(akbank)],
                "Garanti BBVA": [as_result(garanti)],
            }
        )
    )

    result = service.compare(
        "8.000 TL mobil EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
        channel="Mobile",
    )

    assert result.comparisons[0].status == "comparable"
    assert result.comparisons[0].fee_difference == Decimal("0.00")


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


def test_amount_tiered_comparison_uses_the_matching_tier_for_each_bank():
    def tiers(bank, low_fee, middle_fee, high_fee, bounded=False):
        fees = [low_fee, middle_fee, high_fee]
        descriptions = [
            "4.3.1.1.1 8.300 TL ve altı",
            "4.3.1.1.2 8.300,01-399.000 TL arası",
            "4.3.1.1.3 399.000 TL üstü",
        ]
        records = []
        for index, (description, fee) in enumerate(zip(descriptions, fees), start=1):
            records.append(
                make_record(
                    bank,
                    description=description,
                    transaction_type="EFT transfer",
                    fee=None if bounded else fee,
                    minimum_fee=fee if bounded else None,
                    maximum_fee=fee if bounded else None,
                    page=index,
                )
            )
        results = [as_result(record) for record in records]
        return [results[1], results[0], results[2]]

    service = FeeComparisonService(
        StaticRetriever(
            {
                "Akbank": tiers(
                    "Akbank",
                    Decimal("7.97"),
                    Decimal("15.96"),
                    Decimal("199.41"),
                ),
                "Garanti BBVA": tiers(
                    "Garanti BBVA",
                    Decimal("27.84"),
                    Decimal("55.69"),
                    Decimal("398.83"),
                    bounded=True,
                ),
            }
        )
    )

    result = service.compare(
        "8.000 TL EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
        channel="Mobile",
        currency="TRY",
    )

    assert result.banks[0].fee == Decimal("7.97")
    assert result.banks[1].minimum_fee == Decimal("27.84")
    assert result.comparisons[0].status == "comparable"
    assert result.comparisons[0].fee_difference == Decimal("19.87")


def test_comparison_selects_tiers_without_section_numbers():
    descriptions = (
        "8.300 TL ve altı",
        "8.300,01-399.000 TL arası",
        "399.000,01 TL ve üstü",
    )
    fees_by_bank = {
        "Akbank": (Decimal("7.97"), Decimal("15.96"), Decimal("199.41")),
        "Garanti BBVA": (Decimal("27.84"), Decimal("55.69"), Decimal("398.83")),
    }
    results_by_bank = {
        bank: [
            as_result(
                make_record(
                    bank,
                    description=description,
                    channel="Mobile",
                    fee=None,
                    minimum_fee=fee,
                    maximum_fee=fee,
                    page=index,
                )
            )
            for index, (description, fee) in enumerate(zip(descriptions, fees), start=1)
        ]
        for bank, fees in fees_by_bank.items()
    }
    service = FeeComparisonService(StaticRetriever(results_by_bank))

    result = service.compare(
        "8.000 TL EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
        channel="Mobile",
        currency="TRY",
    )

    assert result.banks[0].minimum_fee == Decimal("7.97")
    assert result.banks[1].minimum_fee == Decimal("27.84")


def test_comparison_requests_an_amount_when_fee_tiers_are_ambiguous():
    records = [
        as_result(
            make_record(
                "Akbank",
                description=description,
                page=page,
            )
        )
        for page, description in enumerate(
            (
                "4.3.1.1.1 8.300 TL ve altı",
                "4.3.1.1.2 8.300,01-399.000 TL arası",
                "4.3.1.1.3 399.000 TL üstü",
            ),
            start=1,
        )
    ]
    service = FeeComparisonService(
        StaticRetriever({"Akbank": records, "Garanti BBVA": records})
    )

    result = service.compare(
        "EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
        channel="Mobile",
    )

    assert result.banks[0].status == "ambiguous"
    assert result.status == "not_comparable"
    assert "tutar" in result.banks[0].reason.casefold()


def test_comparison_requests_channel_when_amount_matches_multiple_channels():
    bank_records = [
        as_result(
            make_record(
                bank,
                description="4.3.1.1.1 8.300 TL ve altı",
                channel="Mobile",
                fee=Decimal("7.97"),
                page=1,
            )
        )
        for bank in ("Akbank", "Garanti BBVA")
    ]
    bank_records += [
        as_result(
            make_record(
                bank,
                description="4.3.1.2.1 8.300 TL ve altı",
                channel="ATM",
                fee=Decimal("15.96"),
                page=2,
            )
        )
        for bank in ("Akbank", "Garanti BBVA")
    ]
    service = FeeComparisonService(
        StaticRetriever({"Akbank": bank_records, "Garanti BBVA": bank_records})
    )

    result = service.compare(
        "8.000 TL EFT ücreti",
        ["Akbank", "Garanti BBVA"],
        category="EFT",
    )

    assert result.banks[0].status == "ambiguous"
    assert "kanal" in result.banks[0].reason.casefold()


def test_comparison_requires_two_distinct_banks_and_category():
    service = FeeComparisonService(StaticRetriever({}))

    with pytest.raises(ValueError, match="At least two"):
        service.compare("EFT", ["Akbank"], category="EFT")
    with pytest.raises(ValueError, match="unique"):
        service.compare("EFT", ["Akbank", "akbank"], category="EFT")
