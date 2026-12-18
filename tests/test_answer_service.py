from decimal import Decimal
from typing import Any, Dict, List, Optional

import pytest

from app.ingestion.schemas import FinancialRecord
from app.retrieval.hybrid_retriever import HybridSearchResult
from app.retrieval.record_utils import record_metadata, record_text
from app.services.answer_service import (
    NOT_FOUND_MESSAGE,
    DeterministicAnswerService,
)


class StaticRetriever:
    def __init__(self, results: List[HybridSearchResult]):
        self.results = results
        self.last_query = None
        self.last_filters: Dict[str, Any] = {}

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
        self.last_query = query
        self.last_filters = {
            "bank": bank,
            "category": category,
            "channel": channel,
            "effective_date": effective_date,
            "document_id": document_id,
        }
        return self.results[:limit]


def make_record(
    document_id: str = "akbank_v1",
    bank: str = "Akbank",
    description: str = "Mobil EFT işlem ücreti",
    *,
    fee: Optional[Decimal] = Decimal("10.50"),
    currency: Optional[str] = "TRY",
    category: str = "EFT",
    channel: Optional[str] = "Mobile",
    page: int = 4,
    minimum_fee: Optional[Decimal] = None,
    maximum_fee: Optional[Decimal] = None,
    conditions: Optional[str] = None,
) -> FinancialRecord:
    return FinancialRecord(
        bank=bank,
        category=category,
        channel=channel,
        description=description,
        fee=fee,
        currency=currency,
        minimum_fee=minimum_fee,
        maximum_fee=maximum_fee,
        conditions=conditions,
        document_id=document_id,
        filename=f"{bank.lower()}-tarife.pdf",
        page=page,
        effective_date="2026-01-01",
        source_updated_date="2026-01-15",
        raw_text=description,
    )


def as_result(record: FinancialRecord, rank_score: float = 0.03) -> HybridSearchResult:
    return HybridSearchResult(
        record_id=f"{record.document_id}_{record.page}",
        text=record_text(record),
        metadata=record_metadata(record),
        score=rank_score,
    )


def test_answer_uses_structured_value_and_source_and_extracts_filters():
    record = make_record()
    retriever = StaticRetriever([as_result(record)])
    service = DeterministicAnswerService(retriever)

    answer = service.answer("Akbank mobil EFT ücreti nedir?")

    assert answer.status == "answered"
    assert answer.fee == Decimal("10.50")
    assert answer.currency == "TRY"
    assert answer.bank == "Akbank"
    assert answer.category == "EFT"
    assert answer.channel == "Mobile"
    assert "10,50 TRY" in answer.answer
    assert answer.sources[0].filename == "akbank-tarife.pdf"
    assert answer.sources[0].page == 4
    assert retriever.last_filters["bank"] == "Akbank"
    assert retriever.last_filters["category"] == "EFT"
    assert retriever.last_filters["channel"] == "Mobile"


def test_missing_fee_is_not_reported_as_zero():
    record = make_record(fee=None, currency=None)
    service = DeterministicAnswerService(StaticRetriever([as_result(record)]))

    answer = service.answer("Akbank mobil EFT ücreti")

    assert answer.status == "not_found"
    assert answer.answer == NOT_FOUND_MESSAGE
    assert answer.fee is None
    assert answer.sources == []


def test_query_without_a_recognized_fee_category_is_not_answered():
    service = DeterministicAnswerService(
        StaticRetriever([as_result(make_record())])
    )

    answer = service.answer("Akbank ücret ne kadar?")

    assert answer.status == "not_found"
    assert answer.answer == NOT_FOUND_MESSAGE


@pytest.mark.parametrize(
    "query",
    [
        "Akbank Bitcoin alım satım işlem ücreti nedir?",
        "Garanti BBVA Ethereum transfer komisyonu kaç TL?",
        "Akbank NFT saklama hizmeti için ne kadar ücret alıyor?",
        "Garanti BBVA DeFi staking işlem komisyonu nedir?",
        "Akbank kripto cüzdanından para çekme ücreti kaç?",
        "Garanti BBVA token listeleme ücretini söyler misin?",
        "Akbank kripto madenciliği transfer ücreti nedir?",
        "Garanti BBVA USDT yatırma ve çekme ücretleri nelerdir?",
    ],
)
def test_unsupported_crypto_assets_abstain_before_retrieval(query: str):
    retriever = StaticRetriever([as_result(make_record())])
    service = DeterministicAnswerService(retriever)

    answer = service.answer(query)

    assert answer.status == "not_found"
    assert answer.answer == NOT_FOUND_MESSAGE
    assert retriever.last_query is None


def test_explicit_zero_fee_is_distinct_from_missing_fee():
    record = make_record(fee=Decimal("0"))
    service = DeterministicAnswerService(StaticRetriever([as_result(record)]))

    answer = service.answer("Akbank mobile EFT fee")

    assert answer.status == "answered"
    assert answer.fee == Decimal("0")
    assert "0 TRY" in answer.answer


def test_answer_never_mixes_banks_or_document_versions():
    current_version = make_record(document_id="akbank_v2", fee=Decimal("12.00"), page=10)
    older_version = make_record(document_id="akbank_v1", fee=Decimal("8.00"), page=2)
    other_bank = make_record(
        document_id="garanti_v1",
        bank="Garanti BBVA",
        fee=Decimal("9.00"),
    )
    service = DeterministicAnswerService(
        StaticRetriever(
            [
                as_result(current_version, 0.05),
                as_result(older_version, 0.04),
                as_result(other_bank, 0.03),
            ]
        )
    )

    answer = service.answer("Akbank mobile EFT fee")

    assert answer.status == "answered"
    assert answer.fee == Decimal("12.00")
    assert answer.sources[0].document_id == "akbank_v2"
    assert len(answer.sources) == 1


def test_currency_ambiguity_requests_clarification_unless_currency_is_requested():
    try_record = make_record(fee=Decimal("10.00"), currency="TRY")
    usd_record = make_record(fee=Decimal("3.00"), currency="USD", page=5)
    retriever = StaticRetriever([as_result(try_record), as_result(usd_record)])
    service = DeterministicAnswerService(retriever)

    ambiguous_answer = service.answer("Akbank mobile EFT fee")
    usd_answer = service.answer("Akbank mobile EFT fee in USD")

    assert ambiguous_answer.status == "needs_clarification"
    assert usd_answer.status == "answered"
    assert usd_answer.currency == "USD"
    assert usd_answer.fee == Decimal("3.00")


def test_swift_fee_is_answered_when_currency_is_specified():
    record = make_record(
        bank="Garanti BBVA",
        description="2.1.5 Swift Masrafı",
        fee=None,
        currency="USD",
        category="Other Banking Fees",
        channel=None,
        maximum_fee=Decimal("200"),
    )
    retriever = StaticRetriever([as_result(record)])
    service = DeterministicAnswerService(retriever)

    answer = service.answer("Garanti BBVA SWIFT masrafı USD")

    assert answer.status == "answered"
    assert answer.maximum_fee == Decimal("200")
    assert answer.currency == "USD"
    assert retriever.last_filters["category"] == "Other Banking Fees"


def test_swift_fee_without_currency_requests_clarification():
    usd_record = make_record(
        bank="Garanti BBVA",
        description="2.1.5 Swift Masrafı",
        fee=None,
        currency="USD",
        category="Other Banking Fees",
        channel=None,
        maximum_fee=Decimal("200"),
    )
    try_record = make_record(
        bank="Garanti BBVA",
        description="2.3.5 Swift Masrafı",
        fee=None,
        currency="TRY",
        category="Other Banking Fees",
        channel=None,
        maximum_fee=Decimal("190.48"),
        page=5,
    )
    service = DeterministicAnswerService(
        StaticRetriever([as_result(usd_record), as_result(try_record)])
    )

    answer = service.answer("Garanti BBVA SWIFT masrafı ne kadar?")

    assert answer.status == "needs_clarification"
    assert "para birimini belirtin" in answer.answer


def test_amount_tiered_fee_requests_amount_instead_of_selecting_arbitrary_tier():
    records = [
        make_record(
            description="4.3.1.1.1 8.300 TL ve Altı",
            fee=Decimal("7.97"),
            channel=None,
        ),
        make_record(
            description="4.3.1.1.2 8.300,01 - 399.000 TL arası",
            fee=Decimal("15.96"),
            channel=None,
            page=5,
        ),
        make_record(
            description="4.3.1.1.3 399.000 TL üstü",
            fee=Decimal("199.41"),
            channel=None,
            page=6,
        ),
    ]
    service = DeterministicAnswerService(
        StaticRetriever([as_result(record) for record in records])
    )

    answer = service.answer("Akbank EFT ücreti ne kadar?")

    assert answer.status == "needs_clarification"
    assert "transfer tutarını belirtin" in answer.answer


@pytest.mark.parametrize(
    ("query", "expected_fee"),
    [
        ("Akbank 8.000 TL EFT ücreti", Decimal("7.97")),
        ("Akbank 100.000 TL EFT ücreti", Decimal("15.96")),
        ("Akbank 500.000 TL EFT ücreti", Decimal("199.41")),
    ],
)
def test_explicit_transfer_amount_selects_its_matching_fee_tier(query, expected_fee):
    records = [
        make_record(
            description="4.3.1.1.1 8.300 TL ve Altı",
            fee=Decimal("7.97"),
            channel=None,
        ),
        make_record(
            description="4.3.1.1.2 8.300,01 - 399.000 TL arası",
            fee=Decimal("15.96"),
            channel=None,
            page=5,
        ),
        make_record(
            description="4.3.1.1.3 399.000 TL üstü",
            fee=Decimal("199.41"),
            channel=None,
            page=6,
        ),
    ]
    service = DeterministicAnswerService(
        StaticRetriever([as_result(record) for record in records])
    )

    answer = service.answer(query)

    assert answer.status == "answered"
    assert answer.fee == expected_fee


def test_tier_selection_preserves_amounts_without_section_numbers():
    records = [
        make_record(
            bank="Garanti BBVA",
            description=description,
            fee=None,
            minimum_fee=fee,
            maximum_fee=fee,
        )
        for description, fee in (
            ("8.300 TL ve altı", Decimal("7.97")),
            ("8.300,01-399.000 TL arası", Decimal("15.96")),
            ("399.000,01 TL ve üstü", Decimal("199.41")),
        )
    ]
    service = DeterministicAnswerService(
        StaticRetriever([as_result(record) for record in records])
    )

    answer = service.answer("Garanti BBVA mobil EFT 8.000 TL")

    assert answer.status == "answered"
    assert answer.minimum_fee == Decimal("7.97")


def test_amount_tiered_fee_requests_channel_when_amount_matches_multiple_channels():
    records = [
        make_record(
            description="4.3.1.1.1 8.300 TL ve Altı",
            fee=Decimal("7.97"),
            channel="Mobile",
        ),
        make_record(
            description="4.3.1.2.1 8.300 TL ve Altı",
            fee=Decimal("15.96"),
            channel="ATM",
        ),
    ]
    service = DeterministicAnswerService(
        StaticRetriever([as_result(record) for record in records])
    )

    answer = service.answer("Akbank 8.000 TL EFT ücreti ne kadar?")

    assert answer.status == "needs_clarification"
    assert "kanalı belirtin" in answer.answer


def test_fee_bounds_and_conditions_are_returned_without_collapsing_to_one_fee():
    record = make_record(
        fee=None,
        minimum_fee=Decimal("1000"),
        maximum_fee=Decimal("5000"),
        conditions="İşlem başına uygulanır.",
    )
    service = DeterministicAnswerService(StaticRetriever([as_result(record)]))

    answer = service.answer("Akbank mobile EFT fee")

    assert answer.status == "answered"
    assert answer.fee is None
    assert answer.minimum_fee == Decimal("1000")
    assert answer.maximum_fee == Decimal("5000")
    assert "asgari 1.000 TRY" in answer.answer
    assert "azami 5.000 TRY" in answer.answer
    assert "İşlem başına uygulanır." in answer.answer


def test_tariff_date_is_normalized_and_passed_as_an_exact_filter():
    service = DeterministicAnswerService(
        StaticRetriever([as_result(make_record())])
    )

    answer = service.answer(
        "Akbank mobile EFT fee",
        effective_date="1.1.2026",
    )

    assert answer.status == "answered"
    assert answer.sources[0].effective_date == "2026-01-01"
    assert service.retriever.last_filters["effective_date"] == "2026-01-01"


def test_invalid_tariff_date_is_rejected():
    service = DeterministicAnswerService(StaticRetriever([]))

    with pytest.raises(ValueError, match="Invalid date"):
        service.answer("Akbank EFT", effective_date="31.02.2026")
