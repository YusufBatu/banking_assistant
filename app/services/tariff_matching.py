from decimal import Decimal
import re
from typing import Optional, Tuple

TariffTier = Tuple[Optional[Decimal], Optional[Decimal], bool]

_TARIFF_AMOUNT_PATTERN = re.compile(
    r"(?<![\d.,])(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)(?![\d.,])"
)
_SECTION_CODE_PATTERN = re.compile(r"^\s*\d+(?:\.\d{1,2}){2,}(?![\d.,])\s*")


def _parse_tariff_amount(value: str) -> Decimal:
    return Decimal(value.replace(".", "").replace(",", "."))


def extract_tier_band(description: str) -> Optional[TariffTier]:
    text = _SECTION_CODE_PATTERN.sub("", description, count=1)
    amounts = [
        _parse_tariff_amount(match)
        for match in _TARIFF_AMOUNT_PATTERN.findall(text)
    ]
    if not amounts:
        return None

    if re.search(r"\d\s*[-–—]\s*\d", text) and len(amounts) >= 2:
        return amounts[0], amounts[1], False
    if re.search(r"\balt[ıi]\b", text, re.IGNORECASE):
        return None, amounts[0], False
    if re.search(r"\b(?:üst[üu]|üzeri|üzerinde)\b", text, re.IGNORECASE):
        return amounts[0], None, True
    return None


def extract_query_amount(query: str) -> Optional[Decimal]:
    without_dates = re.sub(
        r"(?<!\d)(?:\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{4})(?!\d)",
        " ",
        query,
    )
    if not re.search(
        r"\b(?:TL|TRY|lira|tutar|miktar|alt[ıi]|üst[üu]|üzeri|arası|arasında|kadar)\b|₺",
        without_dates,
        re.IGNORECASE,
    ):
        return None
    amounts = _TARIFF_AMOUNT_PATTERN.findall(without_dates)
    if len(amounts) != 1:
        return None
    return _parse_tariff_amount(amounts[0])


def amount_is_in_tier(amount: Decimal, tier: TariffTier) -> bool:
    minimum, maximum, minimum_is_exclusive = tier
    if minimum is not None and (
        amount < minimum or (minimum_is_exclusive and amount == minimum)
    ):
        return False
    if maximum is not None and amount > maximum:
        return False
    return True
