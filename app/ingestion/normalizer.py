from datetime import date
from decimal import Decimal, InvalidOperation
import re
from typing import List, Optional, Tuple

from app.ingestion.schemas import FinancialRecord

BANK_ALIASES = {
    "akbank": "Akbank",
    "garanti": "Garanti BBVA",
    "garanti bbva": "Garanti BBVA",
    "garantibbva": "Garanti BBVA",
}

CATEGORY_KEYWORDS = [
    ("FAST", ("fast",)),
    ("EFT", ("eft", "elektronik fon transferi")),
    ("Havale", ("havale",)),
    ("Credit Card", ("kredi kartı", "kredi karti", "aidat", "kart ücreti")),
    ("Cash Withdrawal", ("nakit çekim", "para çekme", "atm")),
    ("Account", ("hesap işletim", "vadesiz", "mevduat")),
]

CHANNEL_KEYWORDS = [
    ("Mobile", ("mobil", "mobile", "akbank mobil", "garanti bbva mobil", "cep")),
    ("Internet", ("internet", "web", "dijital")),
    ("Branch", ("şube", "sube", "gişe")),
    ("ATM", ("atm", "paramatik")),
]

_AMOUNT_PATTERN = re.compile(
    r"(?<![\w.,])(?P<amount>(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?))"
    r"\s*(?P<currency>TL|TRY|USD|EUR)\b",
    re.IGNORECASE,
)
_PERCENTAGE_PATTERN = re.compile(r"%\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*%")


def normalize_bank_name(bank: str) -> str:
    key = re.sub(r"\s+", " ", bank.strip().lower())
    return BANK_ALIASES.get(key, bank.strip())


def normalize_category(text: str) -> str:
    lowered = text.lower()
    for category, keywords in CATEGORY_KEYWORDS:
        if any(kw in lowered for kw in keywords):
            return category
    return "Other Banking Fees"


def normalize_channel(text: str) -> Optional[str]:
    lowered = text.lower()
    for channel, keywords in CHANNEL_KEYWORDS:
        if any(kw in lowered for kw in keywords):
            return channel
    return None


def normalize_date(date_str: Optional[str]) -> Optional[str]:
    """Normalize a valid DD.MM.YYYY, DD/MM/YYYY, or ISO date."""
    if not date_str or not date_str.strip():
        return None
    s = date_str.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            return date.fromisoformat(s).isoformat()
        except ValueError as exc:
            raise ValueError(f"Invalid date: {date_str}") from exc
    m = re.fullmatch(r"(\d{1,2})[./](\d{1,2})[./](\d{4})", s)
    if m:
        day, month, year = m.groups()
        try:
            return date(int(year), int(month), int(day)).isoformat()
        except ValueError as exc:
            raise ValueError(f"Invalid date: {date_str}") from exc
    raise ValueError(f"Unsupported date format: {date_str}")


def _parse_decimal(raw_num: str) -> Decimal:
    if "," in raw_num and "." in raw_num:
        if raw_num.rfind(",") > raw_num.rfind("."):
            normalized = raw_num.replace(".", "").replace(",", ".")
        else:
            normalized = raw_num.replace(",", "")
    elif "," in raw_num:
        normalized = raw_num.replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw_num):
        normalized = raw_num.replace(".", "")
    else:
        normalized = raw_num
    return Decimal(normalized)


def parse_monetary_amounts(text: str) -> List[Tuple[Decimal, str]]:
    """Parse every currency-tagged amount while preserving Turkish separators."""
    amounts: List[Tuple[Decimal, str]] = []
    for match in _AMOUNT_PATTERN.finditer(text):
        try:
            amount = _parse_decimal(match.group("amount"))
        except InvalidOperation:
            continue
        currency = match.group("currency").upper()
        if currency == "TL":
            currency = "TRY"
        amounts.append((amount, currency))
    return amounts


def parse_percentage_values(text: str) -> List[Decimal]:
    """Parse all percentages in text, including multiple tariff rates."""
    percentages: List[Decimal] = []
    for match in _PERCENTAGE_PATTERN.finditer(text):
        raw_pct = (match.group(1) or match.group(2)).replace(",", ".")
        try:
            percentages.append(Decimal(raw_pct))
        except InvalidOperation:
            continue
    return percentages


def parse_monetary_value(text: str) -> Tuple[Optional[Decimal], Optional[str], Optional[Decimal]]:
    """
    Parse Turkish/standard monetary amount or percentage from text.
    Returns (fee_decimal, currency, percentage_decimal). Never converts missing to 0.
    """
    if not text or not text.strip():
        return None, None, None

    amounts = parse_monetary_amounts(text)
    percentages = parse_percentage_values(text)
    curr_match = re.search(r"\b(TL|TRY|USD|EUR)\b", text, re.IGNORECASE)
    currency = "TRY" if curr_match and curr_match.group(1).upper() in ("TL", "TRY") else (
        curr_match.group(1).upper() if curr_match else None
    )
    fee = amounts[0][0] if amounts else None
    return fee, currency, percentages[0] if percentages else None


def normalize_record(record: FinancialRecord, _index: int) -> FinancialRecord:
    """Return a normalized copy of FinancialRecord with deterministic record_id."""
    combined = f"{record.description} {record.raw_text}"
    fee, currency, percentage = parse_monetary_value(record.raw_text)
    has_fee_bounds = record.minimum_fee is not None or record.maximum_fee is not None
    has_percentage_bounds = (
        record.minimum_percentage_fee is not None or record.maximum_percentage_fee is not None
    )

    return record.model_copy(
        update={
            "bank": normalize_bank_name(record.bank),
            "category": record.category or normalize_category(combined),
            "channel": record.channel or normalize_channel(record.description),
            "publication_date": normalize_date(record.publication_date),
            "effective_date": normalize_date(record.effective_date),
            "source_updated_date": normalize_date(record.source_updated_date),
            "fee": record.fee if record.fee is not None else (None if has_fee_bounds else fee),
            "currency": record.currency or currency,
            "percentage_fee": record.percentage_fee
            if record.percentage_fee is not None or has_percentage_bounds
            else (
                percentage
                if record.fee is None and not has_fee_bounds
                else None
            ),
        }
    )
