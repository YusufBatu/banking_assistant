import re
from decimal import Decimal
from itertools import combinations
from typing import List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from app.ingestion.normalizer import normalize_bank_name, normalize_category, normalize_date
from app.ingestion.schemas import FinancialRecord
from app.services.answer_service import AnswerSource, HybridSearchProvider
from app.services.evidence import has_fee_evidence, record_from_search_result
from app.services.tariff_matching import (
    amount_is_in_tier,
    extract_query_amount,
    extract_tier_band,
    format_section_options,
    normalize_record_label,
)


class BankFeeEvidence(BaseModel):
    """One bank's fee evidence from one document and tariff version."""

    bank: str
    status: Literal["found", "not_found", "ambiguous"]
    category: Optional[str] = None
    channel: Optional[str] = None
    transaction_type: Optional[str] = None
    description: Optional[str] = None
    fee: Optional[Decimal] = None
    currency: Optional[str] = None
    minimum_fee: Optional[Decimal] = None
    maximum_fee: Optional[Decimal] = None
    percentage_fee: Optional[Decimal] = None
    minimum_percentage_fee: Optional[Decimal] = None
    maximum_percentage_fee: Optional[Decimal] = None
    conditions: Optional[str] = None
    effective_date: Optional[str] = None
    source_updated_date: Optional[str] = None
    source: Optional[AnswerSource] = None
    reason: Optional[str] = None


class PairwiseFeeDifference(BaseModel):
    """Comparable fee deltas, defined as second_bank minus first_bank."""

    first_bank: str
    second_bank: str
    status: Literal["comparable", "not_comparable"]
    currency: Optional[str] = None
    fee_difference: Optional[Decimal] = None
    minimum_fee_difference: Optional[Decimal] = None
    maximum_fee_difference: Optional[Decimal] = None
    percentage_fee_difference: Optional[Decimal] = None
    minimum_percentage_fee_difference: Optional[Decimal] = None
    maximum_percentage_fee_difference: Optional[Decimal] = None
    reason: Optional[str] = None


class FeeComparisonResponse(BaseModel):
    """Structured multi-bank comparison with explicit evidence and comparability."""

    status: Literal["comparable", "partially_comparable", "not_comparable", "not_found"]
    query: str
    category: str
    channel: Optional[str] = None
    banks: List[BankFeeEvidence] = Field(default_factory=list)
    comparisons: List[PairwiseFeeDifference] = Field(default_factory=list)
    message: str


class FeeComparisonService:
    """Compare compatible fee structures without mixing banks or tariff versions."""

    def __init__(
        self,
        retriever: HybridSearchProvider,
        candidate_limit: int = 20,
    ) -> None:
        if candidate_limit < 1:
            raise ValueError("Candidate limit must be at least 1.")
        self.retriever = retriever
        self.candidate_limit = candidate_limit

    @staticmethod
    def _normalize_channel(channel: Optional[str]) -> Optional[str]:
        if channel is None:
            return None
        aliases = {
            "mobile": "Mobile",
            "mobil": "Mobile",
            "internet": "Internet",
            "web": "Internet",
            "digital": "Internet",
            "dijital": "Internet",
            "branch": "Branch",
            "şube": "Branch",
            "sube": "Branch",
            "atm": "ATM",
        }
        return aliases.get(channel.strip().casefold(), channel.strip())

    @staticmethod
    def _normalized_description(value: str) -> str:
        without_tariff_number = re.sub(r"^\s*\d+(?:\.\d+){2,}\s*", "", value)
        return " ".join(
            re.sub(r"[^\w\s]", " ", without_tariff_number.casefold()).split()
        )

    @staticmethod
    def _normalized_fee_values(
        record: FinancialRecord,
    ) -> Tuple[Optional[Decimal], ...]:
        values = (
            record.fee,
            record.minimum_fee,
            record.maximum_fee,
            record.percentage_fee,
            record.minimum_percentage_fee,
            record.maximum_percentage_fee,
        )
        if (
            record.fee is None
            and record.minimum_fee is not None
            and record.minimum_fee == record.maximum_fee
            and not any(
                value is not None
                for value in (
                    record.percentage_fee,
                    record.minimum_percentage_fee,
                    record.maximum_percentage_fee,
                )
            )
        ):
            return (record.minimum_fee, None, None, None, None, None)
        if (
            record.percentage_fee is None
            and record.minimum_percentage_fee is not None
            and record.minimum_percentage_fee == record.maximum_percentage_fee
            and not any(value is not None for value in values[:3])
        ):
            return (None, None, None, record.minimum_percentage_fee, None, None)
        return values

    @classmethod
    def _fee_shape(cls, record: FinancialRecord) -> Tuple[bool, ...]:
        return tuple(value is not None for value in cls._normalized_fee_values(record))

    @staticmethod
    def _currency(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        currency = value.strip().upper()
        return "TRY" if currency == "TL" else currency

    def _find_evidence(
        self,
        query: str,
        bank: str,
        category: str,
        channel: Optional[str],
        currency: Optional[str],
        effective_date: Optional[str],
        transaction_type: Optional[str],
    ) -> Tuple[BankFeeEvidence, Optional[FinancialRecord]]:
        results = self.retriever.search(
            query,
            limit=self.candidate_limit,
            bank=bank,
            category=category,
            channel=channel,
            effective_date=effective_date,
        )
        records = [record_from_search_result(result) for result in results]
        eligible = [
            record
            for record in records
            if record.bank == bank
            and record.category == category
            and (channel is None or record.channel == channel)
            and (currency is None or self._currency(record.currency) == currency)
            and (effective_date is None or record.effective_date == effective_date)
            and (
                transaction_type is None
                or record.transaction_type == transaction_type
            )
            and has_fee_evidence(record)
        ]
        if not eligible:
            return (
                BankFeeEvidence(
                    bank=bank,
                    status="not_found",
                    category=category,
                    channel=channel,
                    reason="Bu banka için doğrulanabilir ücret kaydı bulunamadı.",
                ),
                None,
            )

        selected = eligible[0]
        same_service = [
            record
            for record in eligible
            if record.document_id == selected.document_id
            and record.category == selected.category
            and record.channel == selected.channel
            and self._normalized_description(record.description)
            == self._normalized_description(selected.description)
        ]
        currencies = {
            self._currency(record.currency)
            for record in same_service
            if record.currency is not None
        }
        if currency is None and len(currencies) > 1:
            return (
                BankFeeEvidence(
                    bank=bank,
                    status="ambiguous",
                    category=category,
                    channel=selected.channel,
                    description=selected.description,
                    reason="Aynı tarife kalemi birden fazla para biriminde bulundu; para birimi belirtin.",
                ),
                None,
            )

        tier_records = [
            record
            for record in eligible
            if record.document_id == selected.document_id
            and record.category == selected.category
            and (channel is None or record.channel == channel)
            and self._currency(record.currency) == self._currency(selected.currency)
            and extract_tier_band(record.description) is not None
        ]
        tier_bands = {
            extract_tier_band(record.description)
            for record in tier_records
        }
        if tier_records:
            amount = extract_query_amount(query)
            if amount is None and len(tier_bands) > 1:
                return (
                    BankFeeEvidence(
                        bank=bank,
                        status="ambiguous",
                        category=category,
                        channel=selected.channel,
                        description=selected.description,
                        reason="Ücret işlem tutarına göre değişiyor; işlem tutarını belirtin.",
                    ),
                    None,
                )
            if amount is None and channel is None:
                fee_signatures = {
                    (
                        self._normalized_fee_values(record),
                        record.currency,
                        record.conditions,
                        record.channel,
                        record.transaction_type,
                    )
                    for record in tier_records
                }
                if len(fee_signatures) > 1:
                    return (
                        BankFeeEvidence(
                            bank=bank,
                            status="ambiguous",
                            category=category,
                            channel=None,
                            description=selected.description,
                            reason="Ücret işlem kanalına göre değişiyor; kanalı belirtin.",
                        ),
                        None,
                    )
            if amount is not None:
                matching_tiers = []
                for record in tier_records:
                    tier = extract_tier_band(record.description)
                    if tier is not None and amount_is_in_tier(amount, tier):
                        matching_tiers.append(record)
                fee_signatures = {
                    (
                        self._normalized_fee_values(record),
                        record.currency,
                        record.conditions,
                        record.channel,
                        record.transaction_type,
                    )
                    for record in matching_tiers
                }
                if not matching_tiers or len(fee_signatures) > 1:
                    options = format_section_options(matching_tiers) if matching_tiers else ""
                    suffix = f" Seçenekler: {options}" if options else ""
                    return (
                        BankFeeEvidence(
                            bank=bank,
                            status="ambiguous",
                            category=category,
                            channel=selected.channel,
                            description=selected.description,
                            reason=(
                                "Belirtilen tutar için tek bir ücret kaydı seçilemedi; "
                                f"kanal veya tarife koşulunu belirtin.{suffix}"
                            ),
                        ),
                        None,
                    )
                selected = matching_tiers[0]

        else:
            same_label_records = [
                record
                for record in eligible
                if record.document_id == selected.document_id
                and (category is None or record.category == category)
                and (channel is None or record.channel == channel)
                and normalize_record_label(record.description)
                == normalize_record_label(selected.description)
            ]
            same_label_signatures = {
                (
                    self._normalized_fee_values(record),
                    record.currency,
                    record.conditions,
                    record.channel,
                )
                for record in same_label_records
            }
            if len(same_label_signatures) > 1:
                options = format_section_options(same_label_records)
                return (
                    BankFeeEvidence(
                        bank=bank,
                        status="ambiguous",
                        category=category,
                        channel=channel,
                        description=selected.description,
                        reason=f"Aynı etiketli birden fazla bölüm bulundu; bölümü belirtin: {options}",
                    ),
                    None,
                )

        source = AnswerSource(
            document_id=selected.document_id,
            filename=selected.filename,
            page=selected.page,
            section_path=selected.section_path,
            effective_date=selected.effective_date,
            source_updated_date=selected.source_updated_date,
        )
        return (
            BankFeeEvidence(
                bank=selected.bank,
                status="found",
                category=selected.category,
                channel=selected.channel,
                transaction_type=selected.transaction_type,
                description=selected.description,
                fee=selected.fee,
                currency=self._currency(selected.currency),
                minimum_fee=selected.minimum_fee,
                maximum_fee=selected.maximum_fee,
                percentage_fee=selected.percentage_fee,
                minimum_percentage_fee=selected.minimum_percentage_fee,
                maximum_percentage_fee=selected.maximum_percentage_fee,
                conditions=selected.conditions,
                effective_date=selected.effective_date,
                source_updated_date=selected.source_updated_date,
                source=source,
            ),
            selected,
        )

    @classmethod
    def _compare_pair(
        cls,
        first: BankFeeEvidence,
        second: BankFeeEvidence,
        first_record: Optional[FinancialRecord],
        second_record: Optional[FinancialRecord],
    ) -> PairwiseFeeDifference:
        def incompatible(reason: str) -> PairwiseFeeDifference:
            return PairwiseFeeDifference(
                first_bank=first.bank,
                second_bank=second.bank,
                status="not_comparable",
                reason=reason,
            )

        if first_record is None or second_record is None:
            return incompatible("Her iki banka için de ücret kanıtı gerekli.")
        if first_record.category != second_record.category:
            return incompatible("İşlem kategorileri aynı değil.")
        if first_record.channel != second_record.channel:
            return incompatible("İşlem kanalları aynı değil.")
        if first_record.transaction_type and second_record.transaction_type:
            if (
                " ".join(first_record.transaction_type.casefold().split())
                != " ".join(second_record.transaction_type.casefold().split())
            ):
                return incompatible("İşlem türleri aynı değil.")
        elif first_record.transaction_type or second_record.transaction_type:
            return incompatible("İşlem türü her iki tarifede de doğrulanamıyor.")
        elif (
            cls._normalized_description(first_record.description)
            != cls._normalized_description(second_record.description)
        ):
            return incompatible("İşlem türü kayıtlarla doğrulanamıyor.")
        if first_record.effective_date is None or second_record.effective_date is None:
            return incompatible("Yürürlük tarihleri doğrulanamadı.")
        if first_record.effective_date != second_record.effective_date:
            return incompatible("Tarifelerin yürürlük tarihleri farklı.")
        if cls._fee_shape(first_record) != cls._fee_shape(second_record):
            return incompatible("Ücret yapıları aynı değil.")
        normalized_conditions = lambda value: " ".join(
            (value or "").casefold().split()
        )
        if normalized_conditions(first_record.conditions) != normalized_conditions(second_record.conditions):
            return incompatible("Ücret koşulları aynı değil.")

        first_values = cls._normalized_fee_values(first_record)
        second_values = cls._normalized_fee_values(second_record)
        amount_fields = first_values[:3]
        if any(value is not None for value in amount_fields):
            first_currency = cls._currency(first_record.currency)
            second_currency = cls._currency(second_record.currency)
            if first_currency is None or second_currency is None:
                return incompatible("Ücret para birimi doğrulanamadı.")
            if first_currency != second_currency:
                return incompatible("Ücret para birimleri aynı değil.")
        else:
            first_currency = None

        def difference(
            first_value: Optional[Decimal],
            second_value: Optional[Decimal],
        ) -> Optional[Decimal]:
            if first_value is None or second_value is None:
                return None
            return second_value - first_value

        return PairwiseFeeDifference(
            first_bank=first.bank,
            second_bank=second.bank,
            status="comparable",
            currency=first_currency,
            fee_difference=difference(first_values[0], second_values[0]),
            minimum_fee_difference=difference(
                first_values[1],
                second_values[1],
            ),
            maximum_fee_difference=difference(
                first_values[2],
                second_values[2],
            ),
            percentage_fee_difference=difference(first_values[3], second_values[3]),
            minimum_percentage_fee_difference=difference(
                first_values[4],
                second_values[4],
            ),
            maximum_percentage_fee_difference=difference(
                first_values[5],
                second_values[5],
            ),
        )

    def compare(
        self,
        query: str,
        banks: Sequence[str],
        *,
        category: str,
        channel: Optional[str] = None,
        transaction_type: Optional[str] = None,
        currency: Optional[str] = None,
        effective_date: Optional[str] = None,
    ) -> FeeComparisonResponse:
        """Return per-bank evidence and Decimal deltas only when comparable."""
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty.")
        if len(banks) < 2:
            raise ValueError("At least two distinct banks are required.")

        normalized_banks = [normalize_bank_name(bank) for bank in banks]
        if any(not bank for bank in normalized_banks):
            raise ValueError("Bank names cannot be empty.")
        if len({bank.casefold() for bank in normalized_banks}) != len(normalized_banks):
            raise ValueError("Bank names must be unique after normalization.")

        normalized_category = normalize_category(category)
        if normalized_category == "Other Banking Fees":
            normalized_category = category.strip()
        if not normalized_category:
            raise ValueError("A transaction category is required for comparison.")

        normalized_date = normalize_date(effective_date) if effective_date else None
        normalized_currency = self._currency(currency)
        normalized_channel = self._normalize_channel(channel)
        evidence_and_records = [
            self._find_evidence(
                query,
                bank,
                normalized_category,
                normalized_channel,
                normalized_currency,
                normalized_date,
                transaction_type,
            )
            for bank in normalized_banks
        ]
        bank_evidence = [item[0] for item in evidence_and_records]
        records = [item[1] for item in evidence_and_records]

        comparisons = [
            self._compare_pair(
                bank_evidence[first_index],
                bank_evidence[second_index],
                records[first_index],
                records[second_index],
            )
            for first_index, second_index in combinations(range(len(banks)), 2)
        ]
        found_count = sum(entry.status == "found" for entry in bank_evidence)
        ambiguous_count = sum(entry.status == "ambiguous" for entry in bank_evidence)
        comparable_count = sum(item.status == "comparable" for item in comparisons)
        if found_count == 0:
            if ambiguous_count:
                status: Literal["comparable", "partially_comparable", "not_comparable", "not_found"] = "not_comparable"
                message = (
                    "Tarife kayıtları bulundu; işlem tutarı, kanal veya para birimi "
                    "netleşmeden karşılaştırma yapılamaz."
                )
            else:
                status = "not_found"
                message = "Karşılaştırılabilir ücret bilgisi bulunamadı."
        elif found_count < len(bank_evidence):
            status = "partially_comparable"
            message = "Bazı bankalar için ücret bilgisi bulunamadı veya belirsiz."
        elif comparable_count == len(comparisons) and found_count == len(bank_evidence):
            status = "comparable"
            message = "Ücretler aynı koşul ve yürürlük tarihinde karşılaştırıldı."
        elif comparable_count > 0:
            status = "partially_comparable"
            message = "Bazı banka çiftleri karşılaştırılamadı; her çiftin gerekçesini inceleyin."
        else:
            status = "not_comparable"
            message = "Ücret kayıtları bulundu ancak karşılaştırılabilirlik doğrulanamadı."

        return FeeComparisonResponse(
            status=status,
            query=query,
            category=normalized_category,
            channel=normalized_channel,
            banks=bank_evidence,
            comparisons=comparisons,
            message=message,
        )
