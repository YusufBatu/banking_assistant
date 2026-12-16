from decimal import Decimal
from typing import Any, List, Literal, Optional

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.ingestion.normalizer import (
    BANK_ALIASES,
    normalize_bank_name,
    normalize_category,
    normalize_channel,
    normalize_date,
)
from app.services.answer_service import AnswerSource, FeeAnswer
from app.services.comparison_service import FeeComparisonResponse

SUPPORTED_BANKS = tuple(sorted(set(BANK_ALIASES.values())))
_CURRENCY_ALIASES = {"TL": "TRY", "TRY": "TRY", "USD": "USD", "EUR": "EUR"}
_CHANNEL_ALIASES = {
    "mobile": "Mobile",
    "mobil": "Mobile",
    "internet": "Internet",
    "web": "Internet",
    "digital": "Internet",
    "dijital": "Internet",
    "branch": "Branch",
    "şube": "Branch",
    "sube": "Branch",
    "gişe": "Branch",
    "gise": "Branch",
    "atm": "ATM",
    "paramatik": "ATM",
}


def _normalize_channel(value: str) -> Optional[str]:
    normalized = normalize_channel(value)
    if normalized is not None:
        return normalized
    return _CHANNEL_ALIASES.get(value.strip().casefold())


class APIRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    bank: Optional[str] = None
    category: Optional[str] = None
    channel: Optional[str] = None
    effective_date: Optional[str] = None
    document_id: Optional[str] = Field(default=None, min_length=1, max_length=128)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query cannot be blank.")
        return value

    @field_validator("bank")
    @classmethod
    def validate_bank(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        bank = normalize_bank_name(value)
        if bank not in SUPPORTED_BANKS:
            raise ValueError("Bank is not supported.")
        return bank

    @field_validator("category")
    @classmethod
    def normalize_category_filter(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Category cannot be blank.")
        return normalize_category(value)

    @field_validator("channel")
    @classmethod
    def normalize_channel_filter(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        channel = _normalize_channel(value)
        if channel is None:
            raise ValueError("Channel is not supported.")
        return channel

    @field_validator("effective_date")
    @classmethod
    def normalize_effective_date(cls, value: Optional[str]) -> Optional[str]:
        return normalize_date(value)


class SearchRequest(APIRequest):
    limit: int = Field(default=5, ge=1, le=50)


class AskRequest(APIRequest):
    currency: Optional[str] = None

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        currency = _CURRENCY_ALIASES.get(value.strip().upper())
        if currency is None:
            raise ValueError("Currency must be TL, TRY, USD, or EUR.")
        return currency


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    banks: List[str] = Field(min_length=2, max_length=10)
    category: str = Field(min_length=1, max_length=100)
    channel: Optional[str] = None
    transaction_type: Optional[str] = Field(default=None, max_length=200)
    currency: Optional[str] = None
    effective_date: Optional[str] = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query cannot be blank.")
        return value

    @field_validator("banks")
    @classmethod
    def normalize_banks(cls, values: List[str]) -> List[str]:
        banks = [normalize_bank_name(value) for value in values]
        if any(bank not in SUPPORTED_BANKS for bank in banks):
            raise ValueError("One or more banks are not supported.")
        return banks

    @model_validator(mode="after")
    def validate_unique_banks(self) -> "CompareRequest":
        if len({bank.casefold() for bank in self.banks}) != len(self.banks):
            raise ValueError("Bank names must be unique.")
        return self

    @field_validator("category")
    @classmethod
    def normalize_category_value(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Category cannot be blank.")
        return normalize_category(value)

    @field_validator("channel")
    @classmethod
    def normalize_channel_value(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        channel = _normalize_channel(value)
        if channel is None:
            raise ValueError("Channel is not supported.")
        return channel

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        currency = _CURRENCY_ALIASES.get(value.strip().upper())
        if currency is None:
            raise ValueError("Currency must be TL, TRY, USD, or EUR.")
        return currency

    @field_validator("effective_date")
    @classmethod
    def normalize_effective_date(cls, value: Optional[str]) -> Optional[str]:
        return normalize_date(value)


class IngestMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bank_name: str
    document_version: str = Field(
        default="v1",
        min_length=1,
        max_length=40,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
    )
    publication_date: Optional[str] = None
    effective_date: Optional[str] = None
    source_url: Optional[AnyHttpUrl] = None

    @field_validator("bank_name")
    @classmethod
    def normalize_bank(cls, value: str) -> str:
        bank = normalize_bank_name(value)
        if bank not in SUPPORTED_BANKS:
            raise ValueError("Bank is not supported.")
        return bank

    @field_validator("publication_date", "effective_date")
    @classmethod
    def normalize_dates(cls, value: Optional[str]) -> Optional[str]:
        return normalize_date(value)


class SearchRecordResponse(BaseModel):
    bank: str
    category: Optional[str] = None
    transaction_type: Optional[str] = None
    channel: Optional[str] = None
    description: str
    fee: Optional[Decimal] = None
    currency: Optional[str] = None
    minimum_fee: Optional[Decimal] = None
    maximum_fee: Optional[Decimal] = None
    percentage_fee: Optional[Decimal] = None
    minimum_percentage_fee: Optional[Decimal] = None
    maximum_percentage_fee: Optional[Decimal] = None
    conditions: Optional[str] = None
    source: AnswerSource


class SearchResultItem(BaseModel):
    rank: int
    record_id: str
    score: float
    reranker_score: Optional[float] = None
    record: SearchRecordResponse


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResultItem]
    duration_ms: float


class AskResponse(FeeAnswer):
    duration_ms: float


class CompareResponse(FeeComparisonResponse):
    duration_ms: float


class IngestResponse(BaseModel):
    status: Literal["ingested", "reprocessed", "duplicate"]
    document_id: str
    record_count: int
    duration_ms: float


class BanksResponse(BaseModel):
    banks: List[str]


class DocumentSummary(BaseModel):
    document_id: str
    bank_name: str
    filename: str
    document_version: str
    publication_date: Optional[str] = None
    effective_date: Optional[str] = None
    record_count: Optional[int] = None


class DocumentsResponse(BaseModel):
    documents: List[DocumentSummary]


class APIErrorResponse(BaseModel):
    error: str
    message: str
    details: Optional[Any] = None


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    app_name: str
    version: str
    environment: str
