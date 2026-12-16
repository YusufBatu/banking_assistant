from decimal import Decimal, InvalidOperation
import re
from typing import Optional, Tuple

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
    ("Mobile", ("mobil", "akbank mobil", "garanti bbva mobil", "cep")),
    ("Internet", ("internet", "web", "dijital")),
    ("Branch", ("şube", "sube", "gişe")),
    ("ATM", ("atm", "paramatik")),
]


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
    """Normalize DD.MM.YYYY or YYYY-MM-DD to ISO YYYY-MM-DD."""
    if not date_str or not date_str.strip():
        return None
    s = date_str.strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s
    m = re.match(r"^(\d{2})[./](\d{2})[./](\d{4})$", s)
    if m:
        day, month, year = m.groups()
        return f"{year}-{month}-{day}"
    return s


def parse_monetary_value(text: str) -> Tuple[Optional[Decimal], Optional[str], Optional[Decimal]]:
    """
    Parse Turkish/standard monetary amount or percentage from text.
    Returns (fee_decimal, currency, percentage_decimal). Never converts missing to 0.
    """
    if not text or not text.strip():
        return None, None, None

    pct_match = re.search(r"%\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*%", text)
    percentage: Optional[Decimal] = None
    if pct_match:
        raw_pct = (pct_match.group(1) or pct_match.group(2)).replace(",", ".")
        try:
            percentage = Decimal(raw_pct)
        except InvalidOperation:
            percentage = None

    curr_match = re.search(r"\b(TL|TRY|USD|EUR)\b", text, re.IGNORECASE)
    currency = "TRY" if curr_match and curr_match.group(1).upper() in ("TL", "TRY") else (
        curr_match.group(1).upper() if curr_match else None
    )

    amt_match = re.search(r"(\d{1,3}(?:\.\d{3})*,\d+|\d+(?:[.,]\d+)?)\s*(?:TL|TRY|USD|EUR)\b", text, re.IGNORECASE)
    fee: Optional[Decimal] = None
    if amt_match:
        raw_num = amt_match.group(1)
        if "," in raw_num and "." in raw_num:
            raw_num = raw_num.replace(".", "").replace(",", ".")
        elif "," in raw_num:
            raw_num = raw_num.replace(",", ".")
        try:
            fee = Decimal(raw_num)
        except InvalidOperation:
            fee = None

    return fee, currency, percentage


def normalize_record(record: FinancialRecord, index: int) -> FinancialRecord:
    """Return a normalized copy of FinancialRecord with deterministic record_id."""
    combined = f"{record.description} {record.raw_text}"
    fee, currency, percentage = parse_monetary_value(record.raw_text)

    return record.model_copy(
        update={
            "bank": normalize_bank_name(record.bank),
            "category": record.category or normalize_category(combined),
            "channel": record.channel or normalize_channel(combined),
            "publication_date": normalize_date(record.publication_date),
            "effective_date": normalize_date(record.effective_date),
            "fee": record.fee if record.fee is not None else fee,
            "currency": record.currency or currency,
            "percentage_fee": record.percentage_fee if record.percentage_fee is not None else percentage,
        }
    )
