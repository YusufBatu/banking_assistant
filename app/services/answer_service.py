import re
from decimal import Decimal
from typing import List, Literal, Optional, Protocol, Tuple
from pydantic import BaseModel, Field

from app.ingestion.normalizer import (
    BANK_ALIASES,
    normalize_bank_name,
    normalize_category,
    normalize_date,
)
from app.ingestion.schemas import FinancialRecord
from app.retrieval.hybrid_retriever import HybridSearchResult
from app.services.evidence import has_fee_evidence, record_from_search_result
from app.services.tariff_matching import (
    amount_is_in_tier,
    extract_query_amount,
    extract_tier_band,
    format_section_options,
    normalize_record_label,
)

NOT_FOUND_MESSAGE = "Bu bilgi mevcut tarifelerde bulunamadı."

_CURRENCY_ALIASES = {
    "TL": "TRY",
    "TRY": "TRY",
    "USD": "USD",
    "EUR": "EUR",
}

_CATEGORY_PATTERNS = (
    ("FAST", r"(?<!\w)fast(?!\w)"),
    ("EFT", r"(?<!\w)eft(?!\w)|elektronik fon transferi"),
    ("Havale", r"(?<!\w)havale(?!\w)"),
    ("Credit Card", r"kredi kart[ıi]|credit card|kart aidatı|kart ücreti|card fee"),
    ("Cash Withdrawal", r"nakit çekim|para çekme|cash withdrawal|(?<!\w)atm(?!\w)"),
    ("Account", r"hesap işletim|hesap isletim|vadesiz|mevduat|account maintenance"),
    ("Other Banking Fees", r"(?<!\w)swift(?!\w)"),
)
_UNSUPPORTED_ASSET_PATTERN = re.compile(
    r"(?<!\w)(?:kripto|bitcoin|btc|ethereum|eth|nft|defi|usdt|usdc|dai|"
    r"stablecoin|stable\s+coin|token\s+(?:listeleme|listing))(?!\w)",
    re.IGNORECASE,
)


class HybridSearchProvider(Protocol):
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
        ...


class AnswerSource(BaseModel):
    """Source location and tariff dates backing a deterministic answer."""

    document_id: str
    filename: str
    page: int
    section_path: Optional[str] = None
    effective_date: Optional[str] = None
    source_updated_date: Optional[str] = None


class FeeAnswer(BaseModel):
    """Structured answer whose financial values are taken from one tariff record."""

    status: Literal["answered", "not_found", "needs_clarification"]
    answer: str
    bank: Optional[str] = None
    category: Optional[str] = None
    channel: Optional[str] = None
    description: Optional[str] = None
    fee: Optional[Decimal] = None
    currency: Optional[str] = None
    minimum_fee: Optional[Decimal] = None
    maximum_fee: Optional[Decimal] = None
    percentage_fee: Optional[Decimal] = None
    minimum_percentage_fee: Optional[Decimal] = None
    maximum_percentage_fee: Optional[Decimal] = None
    conditions: Optional[str] = None
    sources: List[AnswerSource] = Field(default_factory=list)


class DeterministicAnswerService:
    """Answer tariff questions only from a single retrieved financial record."""

    def __init__(self, retriever: HybridSearchProvider, candidate_limit: int = 20) -> None:
        if candidate_limit < 1:
            raise ValueError("Candidate limit must be at least 1.")
        self.retriever = retriever
        self.candidate_limit = candidate_limit

    @staticmethod
    def _detect_bank(query: str) -> Optional[str]:
        lowered = query.casefold()
        aliases = sorted(BANK_ALIASES, key=len, reverse=True)
        for alias in aliases:
            if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", lowered):
                return BANK_ALIASES[alias]
        return None

    @staticmethod
    def _detect_channel(query: str) -> Optional[str]:
        lowered = query.casefold()
        if re.search(
            r"(?<!\w)mobil(?!\w)|(?<!\w)mobile(?!\w)|(?<!\w)cep(?!\w)",
            lowered,
        ):
            return "Mobile"
        if re.search(r"şube|sube|gişe|gise|(?<!\w)branch(?!\w)", lowered):
            return "Branch"
        if re.search(r"internet|web|dijital|(?<!\w)online(?!\w)", lowered):
            return "Internet"
        if re.search(r"(?<!\w)atm(?!\w)|paramatik", lowered):
            return "ATM"
        return None

    @staticmethod
    def _detect_category(query: str) -> Optional[str]:
        for category, pattern in _CATEGORY_PATTERNS:
            if re.search(pattern, query, re.IGNORECASE):
                return category
        return None

    @staticmethod
    def _detect_currency(query: str) -> Optional[str]:
        match = re.search(r"(?<!\w)(TL|TRY|USD|EUR)(?!\w)", query, re.IGNORECASE)
        if match is None:
            return None
        return _CURRENCY_ALIASES[match.group(1).upper()]

    @staticmethod
    def _detect_effective_date(query: str) -> Optional[str]:
        match = re.search(
            r"(?<!\d)(\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{4})(?!\d)",
            query,
        )
        return normalize_date(match.group(1)) if match else None

    @staticmethod
    def _format_decimal(value: Decimal) -> str:
        raw = format(value, "f")
        integer, separator, fraction = raw.partition(".")
        sign = ""
        if integer.startswith("-"):
            sign, integer = "-", integer[1:]
        grouped_integer = f"{int(integer):,}".replace(",", ".")
        if separator:
            return f"{sign}{grouped_integer},{fraction}"
        return f"{sign}{grouped_integer}"

    @classmethod
    def _build_answer_text(cls, record: FinancialRecord) -> str:
        components: List[str] = []
        if record.fee is not None:
            amount = cls._format_decimal(record.fee)
            components.append(
                f"{amount} {record.currency}" if record.currency else amount
            )
        if record.minimum_fee is not None:
            amount = cls._format_decimal(record.minimum_fee)
            components.append(
                f"asgari {amount} {record.currency}" if record.currency else f"asgari {amount}"
            )
        if record.maximum_fee is not None:
            amount = cls._format_decimal(record.maximum_fee)
            components.append(
                f"azami {amount} {record.currency}" if record.currency else f"azami {amount}"
            )
        if record.percentage_fee is not None:
            components.append(f"oran %{cls._format_decimal(record.percentage_fee)}")
        if record.minimum_percentage_fee is not None:
            components.append(
                f"asgari oran %{cls._format_decimal(record.minimum_percentage_fee)}"
            )
        if record.maximum_percentage_fee is not None:
            components.append(
                f"azami oran %{cls._format_decimal(record.maximum_percentage_fee)}"
            )
        if not components:
            components.append("Tarifede ücretsiz olduğu açıkça belirtilmiş.")

        answer = (
            f"{record.bank} tarifesinde '{record.description}' için "
            f"{'; '.join(components)}."
        )
        if record.conditions:
            answer += f" Koşul: {record.conditions}"
        return answer

    @staticmethod
    def _not_found(
        bank: Optional[str] = None,
        category: Optional[str] = None,
        channel: Optional[str] = None,
    ) -> FeeAnswer:
        return FeeAnswer(
            status="not_found",
            answer=NOT_FOUND_MESSAGE,
            bank=bank,
            category=category,
            channel=channel,
        )

    @staticmethod
    def _needs_clarification(
        message: str,
        bank: Optional[str] = None,
        category: Optional[str] = None,
        channel: Optional[str] = None,
    ) -> FeeAnswer:
        return FeeAnswer(
            status="needs_clarification",
            answer=message,
            bank=bank,
            category=category,
            channel=channel,
        )

    @staticmethod
    def _fee_signature(record: FinancialRecord) -> Tuple[Optional[Decimal], ...]:
        return (
            record.fee,
            record.minimum_fee,
            record.maximum_fee,
            record.percentage_fee,
            record.minimum_percentage_fee,
            record.maximum_percentage_fee,
        )

    def answer(
        self,
        query: str,
        *,
        bank: Optional[str] = None,
        category: Optional[str] = None,
        channel: Optional[str] = None,
        currency: Optional[str] = None,
        effective_date: Optional[str] = None,
        document_id: Optional[str] = None,
    ) -> FeeAnswer:
        """Return one cited tariff value, or an explicit unsupported response."""
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty.")

        requested_bank = normalize_bank_name(bank) if bank else self._detect_bank(query)
        if category:
            requested_category = normalize_category(category)
            if (
                requested_category == "Other Banking Fees"
                and self._detect_category(query) != "Other Banking Fees"
            ):
                requested_category = None
        else:
            requested_category = self._detect_category(query)
        requested_channel = self._detect_channel(query)
        if channel is not None:
            requested_channel = self._detect_channel(channel) or channel
        requested_currency = (
            _CURRENCY_ALIASES.get(currency.strip().upper(), currency.strip().upper())
            if currency
            else self._detect_currency(query)
        )
        requested_date = normalize_date(effective_date) if effective_date else (
            self._detect_effective_date(query)
        )

        if _UNSUPPORTED_ASSET_PATTERN.search(query):
            return self._not_found(requested_bank, requested_category, requested_channel)

        if requested_category is None:
            return self._not_found(requested_bank, requested_category, requested_channel)

        results = self.retriever.search(
            query,
            limit=self.candidate_limit,
            bank=requested_bank,
            category=requested_category,
            channel=requested_channel,
            effective_date=requested_date,
            document_id=document_id,
        )
        records = [record_from_search_result(result) for result in results]
        eligible = [
            record
            for record in records
            if (requested_bank is None or record.bank == requested_bank)
            and (requested_category is None or record.category == requested_category)
            and (requested_channel is None or record.channel == requested_channel)
            and (requested_currency is None or record.currency == requested_currency)
            and (requested_date is None or record.effective_date == requested_date)
            and (document_id is None or record.document_id == document_id)
            and has_fee_evidence(record)
        ]
        if not eligible:
            return self._not_found(requested_bank, requested_category, requested_channel)

        selected = eligible[0]
        selected_label = normalize_record_label(selected.description)
        selected_document_records = [
            record
            for record in eligible
            if record.bank == selected.bank
            and record.document_id == selected.document_id
            and (requested_category is None or record.category == selected.category)
            and (requested_channel is None or record.channel == requested_channel)
            and normalize_record_label(record.description) == selected_label
        ]
        currencies = {
            record.currency
            for record in selected_document_records
            if record.currency is not None
        }
        if requested_currency is None and len(currencies) > 1:
            currency_names = ", ".join(sorted(currencies))
            return self._needs_clarification(
                f"Bu ücret {currency_names} para birimlerinde listelenmiş. "
                "Lütfen para birimini belirtin.",
                selected.bank,
                selected.category,
                requested_channel,
            )

        tier_records = [
            record
            for record in eligible
            if record.bank == selected.bank
            and record.document_id == selected.document_id
            and record.category == selected.category
            and (requested_channel is None or record.channel == requested_channel)
            and record.currency == selected.currency
            and extract_tier_band(record.description) is not None
        ]
        tier_bands = {
            extract_tier_band(record.description)
            for record in tier_records
        }
        transaction_amount = extract_query_amount(query) if tier_records else None
        if tier_records:
            channels = {record.channel for record in tier_records}
            if transaction_amount is None and len(tier_bands) > 1:
                details = "transfer tutarını"
                if requested_channel is None and len(channels) > 1:
                    details += " ve kanalı"
                return self._needs_clarification(
                    f"Bu ücret işlem tutarına göre değişiyor. Lütfen {details} belirtin.",
                    selected.bank,
                    selected.category,
                    requested_channel,
                )
            if (
                transaction_amount is None
                and requested_channel is None
                and len(channels) > 1
                and len({self._fee_signature(record) for record in tier_records}) > 1
            ):
                return self._needs_clarification(
                    "Bu ücret işlem kanalına göre değişiyor. Lütfen kanalı belirtin.",
                    selected.bank,
                    selected.category,
                    requested_channel,
                )

        if tier_records and transaction_amount is not None:
            matching_tiers = []
            for record in tier_records:
                band = extract_tier_band(record.description)
                if band is not None and amount_is_in_tier(transaction_amount, band):
                    matching_tiers.append(record)
            matching_channels = {record.channel for record in matching_tiers}
            if requested_channel is None and len(matching_channels) > 1:
                return self._needs_clarification(
                    "Bu tutar birden fazla işlem kanalında ücretlendiriliyor. "
                    "Lütfen kanalı belirtin.",
                    selected.bank,
                    selected.category,
                    requested_channel,
                )
            signatures = {
                (self._fee_signature(record), record.conditions)
                for record in matching_tiers
            }
            if not matching_tiers or len(signatures) > 1:
                options = format_section_options(matching_tiers) if matching_tiers else ""
                suffix = f" Seçenekler: {options}" if options else ""
                return self._needs_clarification(
                    "Belirtilen tutar tek bir tarife dilimiyle eşleştirilemedi. "
                    f"Lütfen işlem tutarını veya tarife aralığını kontrol edin.{suffix}",
                    selected.bank,
                    selected.category,
                    selected.channel,
                )
            selected = matching_tiers[0]
        elif len({self._fee_signature(record) for record in selected_document_records}) > 1:
            options = format_section_options(selected_document_records)
            return self._needs_clarification(
                f"Aynı etiketli birden fazla bölüm bulundu; lütfen bölümü belirtin: {options}",
                selected.bank,
                selected.category,
                requested_channel,
            )

        source = AnswerSource(
            document_id=selected.document_id,
            filename=selected.filename,
            page=selected.page,
            section_path=selected.section_path,
            effective_date=selected.effective_date,
            source_updated_date=selected.source_updated_date,
        )
        return FeeAnswer(
            status="answered",
            answer=self._build_answer_text(selected),
            bank=selected.bank,
            category=selected.category,
            channel=selected.channel,
            description=selected.description,
            fee=selected.fee,
            currency=selected.currency,
            minimum_fee=selected.minimum_fee,
            maximum_fee=selected.maximum_fee,
            percentage_fee=selected.percentage_fee,
            minimum_percentage_fee=selected.minimum_percentage_fee,
            maximum_percentage_fee=selected.maximum_percentage_fee,
            conditions=selected.conditions,
            sources=[source],
        )
