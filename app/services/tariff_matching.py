from decimal import Decimal
import re
from typing import Dict, List, Optional, Sequence, Tuple

from app.ingestion.schemas import FinancialRecord

TariffTier = Tuple[Optional[Decimal], Optional[Decimal], bool]

# Configurable map of canonical intent/product keys -> (query triggers, BM25 expansion terms).
DISTINCTIVE_TERM_GROUPS: Dict[str, Tuple[Tuple[str, ...], str]] = {
    "outgoing": (("giden", "gönderilen", "gönderme", "gonderilen", "gonderme"), "giden gönderilen"),
    "incoming": (("gelen", "alınan", "alinan"), "gelen"),
    "mobile": (("mobil", "mobile", "cep"), "mobil mobile"),
    "internet": (("internet", "web", "dijital", "online"), "internet web"),
    "branch": (("şube", "sube", "gişe", "gise", "branch"), "şube diğer kanallar"),
    "atm": (("atm", "paramatik"), "atm"),
    "eft": (("eft", "elektronik fon transfer"), "eft elektronik fon transferi"),
    "havale": (("havale",), "havale"),
    "fast": (("fast",), "fast"),
    "project_finance": (
        ("proje finansman", "satın alım", "birleşme", "özelleştirme", "yapılandırılmış finansman"),
        "proje finansmanı yapılandırılmış finansman",
    ),
    "standard_credit": (
        ("nakdi kredi", "ticari kredi", "kredi tahsis", "taahhüt", "yapılandırma", "temdit"),
        "kredi tahsis ve kredi kullandırım kredi riski süreci",
    ),
}


def extract_distinctive_terms(
    query: str,
    term_groups: Optional[Dict[str, Tuple[Tuple[str, ...], str]]] = None,
) -> List[str]:
    """Return canonical expansion terms matching direction, channel, or product cues in query."""
    groups = term_groups or DISTINCTIVE_TERM_GROUPS
    lowered = query.casefold()
    terms: List[str] = []
    for triggers, expansion in groups.values():
        if any(re.search(rf"(?<!\w){re.escape(trigger)}(?!\w)", lowered) for trigger in triggers):
            for token in expansion.split():
                if token not in terms:
                    terms.append(token)
    return terms


def expand_bm25_query(
    query: str,
    term_groups: Optional[Dict[str, Tuple[Tuple[str, ...], str]]] = None,
) -> str:
    """Append distinctive canonical terms not already present in query for BM25 search."""
    lowered = query.casefold()
    additions = [
        term
        for term in extract_distinctive_terms(query, term_groups=term_groups)
        if not re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered)
    ]
    return f"{query} {' '.join(additions)}" if additions else query


def normalize_record_label(description: str) -> str:
    """Strip hierarchical section numbering to compare record labels."""
    return re.sub(r"^\s*\d+(?:\.\d+)+\.?\s*", "", description).strip().casefold()


def format_section_options(records: Sequence[FinancialRecord]) -> str:
    """Format distinct section_path options for clarification messages."""
    options = sorted({(r.section_path or r.description).strip() for r in records if (r.section_path or r.description).strip()})
    return "; ".join(options)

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
