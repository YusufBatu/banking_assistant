import logging
from decimal import Decimal
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import pdfplumber

from app.ingestion.normalizer import (
    normalize_date,
    parse_monetary_amounts,
    parse_percentage_values,
)
from app.ingestion.schemas import FinancialRecord

logger = logging.getLogger(__name__)


def _clean_cell(cell: Optional[str]) -> str:
    """Normalize whitespace and line breaks inside a table cell."""
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell)).strip()


def _column_map(table: List[List[Optional[str]]]) -> Dict[str, int]:
    headings = {
        "hizmet türü": "description",
        "asgari tutar": "minimum_fee",
        "asgari oran": "minimum_percentage_fee",
        "azami tutar": "maximum_fee",
        "azami oran": "maximum_percentage_fee",
        "açıklama": "conditions",
        "güncelleme tarihi": "source_updated_date",
    }
    for row in table:
        mapping = {
            headings[cell.casefold()]: index
            for index, value in enumerate(row)
            if (cell := _clean_cell(value).casefold()) in headings
        }
        if "minimum_fee" in mapping or "maximum_fee" in mapping:
            price_columns = [
                mapping[key]
                for key in (
                    "minimum_fee",
                    "minimum_percentage_fee",
                    "maximum_fee",
                    "maximum_percentage_fee",
                )
                if key in mapping
            ]
            if "conditions" not in mapping and price_columns:
                conditions_index = max(price_columns) + 1
                if conditions_index < len(row):
                    mapping["conditions"] = conditions_index
            return mapping
    return {}


def _row_description(cells: List[str], columns: Dict[str, int]) -> str:
    candidates: List[str] = []
    description_index = columns.get("description")
    if description_index is not None and description_index < len(cells):
        candidates.append(cells[description_index])

    price_columns = [
        columns[key]
        for key in ("minimum_fee", "maximum_fee", "minimum_percentage_fee", "maximum_percentage_fee")
        if key in columns
    ]
    stop_index = min(price_columns) if price_columns else len(cells)
    candidates.extend(cells[:stop_index])

    for candidate in candidates:
        if not candidate or re.fullmatch(r"\d+(?:\.\d+)+", candidate):
            continue
        if re.search(r"[^\W\d_]", candidate, flags=re.UNICODE):
            return candidate

    non_empty = [cell for cell in cells if cell]
    if non_empty and re.fullmatch(r"\d+(?:\.\d+)+", non_empty[0]) and len(non_empty) > 1:
        return non_empty[1]
    return non_empty[0] if non_empty else ""


def _cell(cells: List[str], columns: Dict[str, int], field: str) -> str:
    index = columns.get(field)
    return cells[index] if index is not None and index < len(cells) else ""


def _is_financial_value_cell(value: str) -> bool:
    if not re.search(r"\d|%", value):
        return False
    without_currency = re.sub(r"\b(?:TL|TRY|USD|EUR)\b", "", value, flags=re.IGNORECASE)
    return not re.search(r"[^\d\s.,%/()+\-]", without_currency)


def _source_date(value: str) -> Optional[str]:
    matches = list(re.finditer(
        r"(?<!\d)(\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{4})(?!\d)",
        value,
    ))
    return normalize_date(matches[-1].group(1)) if matches else None


def _section_category(text: str) -> Optional[str]:
    categories = (
        ("EFT", r"(?<!\w)eft(?!\w)|elektronik fon transfer"),
        ("FAST", r"(?<!\w)fast(?!\w)"),
        ("Havale", r"(?<!\w)havale(?!\w)"),
        ("Credit Card", r"kredi kart[ıi]"),
        ("Cash Withdrawal", r"para çekme|nakit çekim"),
        ("Account", r"hesap işletim|hesap isletim|vadesiz|mevduat"),
    )
    for category, pattern in categories:
        if re.search(pattern, text, re.IGNORECASE):
            return category
    return None


def _section_channels(text: str) -> Optional[Tuple[str, ...]]:
    lowered = text.casefold().replace("i\u0307", "i")
    has_mobile = bool(re.search(r"mobil|mobile|cep", lowered))
    has_internet = bool(re.search(r"internet|web", lowered))
    if has_mobile and has_internet:
        return ("Mobile", "Internet")
    if has_mobile:
        return ("Mobile",)
    if has_internet:
        return ("Internet",)
    if re.search(r"(?<!\w)atm(?!\w)|paramatik", lowered):
        return ("ATM",)
    if re.search(r"şube|sube|gişe|gise|branch", lowered):
        return ("Branch",)
    return None


def _heading_code(text: str) -> Optional[str]:
    match = re.match(r"^\s*(\d+(?:\.\d{1,2})*)\.?(?=\s|$)", text)
    if not match:
        return None
    code = match.group(1)
    if re.match(r"^\s*\d{1,2}[./]\d{1,2}[./]\d{4}", text):
        return None
    return code


def _clean_heading_title(text: str) -> str:
    cleaned = re.sub(r"^\s*\d+(?:\.\d+)*\.?\s*", "", text).strip()
    return re.sub(r"\(\d+\)\s*$", "", cleaned).strip() or text.strip()


def _is_heading_noise(text: str) -> bool:
    if len(text) > 160:
        return True
    if text.startswith("*"):
        return True
    return bool(
        re.match(
            r"^(?:TİCARİ MÜŞTERİLERDEN ALINABİLECEK|BSMV\s+hariç|Not:|Açıklama\b)",
            text,
            re.IGNORECASE,
        )
    )


def _update_heading_stack(
    stack: List[Tuple[Optional[str], str]],
    description: str,
    explicit_code: Optional[str] = None,
) -> None:
    if _is_heading_noise(description):
        return
    code = explicit_code or _heading_code(description)
    title = _clean_heading_title(description)
    if not title:
        return
    if code is not None:
        while stack and (
            stack[-1][0] is None or not code.startswith(f"{stack[-1][0]}.")
        ):
            stack.pop()
        stack.append((code, title))
        return
    while stack and stack[-1][0] is None:
        stack.pop()
    stack.append((None, title))


def _section_context(
    stack: List[Tuple[Optional[str], str]],
    row_code: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    if not stack:
        return None, None
    active = [
        (code, title)
        for code, title in stack
        if code is None or row_code is None or (row_code != code and row_code.startswith(f"{code}."))
    ]
    if not active:
        return None, None
    return active[-1][1], " > ".join(title for _, title in active)


def _section_code(text: str) -> Optional[str]:
    match = re.match(r"\s*(\d+(?:\.\d{1,2})+)(?![\d.,])", text)
    return match.group(1) if match else None


def _recover_cookie_overlay_fee_row(
    raw_text: str,
    page_text: str,
) -> Optional[Tuple[str, Decimal, str, Optional[str]]]:
    money_pattern = re.compile(
        r"(?<![\w.,])(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)"
        r"\s*(?:TL|TRY|USD|EUR)\b",
        re.IGNORECASE,
    )
    for line in page_text.splitlines():
        cleaned_line = _clean_cell(line)
        row_code = _section_code(cleaned_line)
        if row_code is None or row_code not in raw_text:
            continue

        money_tokens = []
        for match in money_pattern.finditer(cleaned_line):
            amounts = parse_monetary_amounts(match.group())
            if amounts:
                money_tokens.append((amounts[0], match.start()))
        if len(money_tokens) != 3:
            continue

        repeated_amounts = {
            amount
            for amount, _ in money_tokens
            if sum(candidate == amount for candidate, _ in money_tokens) == 2
        }
        if len(repeated_amounts) != 1:
            continue
        fee_amount = next(iter(repeated_amounts))
        fee_positions = [
            position
            for amount, position in money_tokens
            if amount == fee_amount
        ]
        description = cleaned_line[: fee_positions[0]].strip()
        if (
            _section_code(description) != row_code
            or not re.search(
                r"\b(?:alt[ıi]|arası|arasında|üst[üu]|üzeri)\b",
                description,
                re.IGNORECASE,
            )
        ):
            continue
        return description, fee_amount[0], fee_amount[1], _source_date(cleaned_line)
    return None


def extract_tables_as_records(
    pdf_path: Path,
    bank: str,
    document_id: str,
    publication_date: Optional[str] = None,
    effective_date: Optional[str] = None,
) -> List[FinancialRecord]:
    """Extract tables from a PDF using pdfplumber and convert rows to FinancialRecord."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    page_tables: List[Tuple[int, List[List[Optional[str]]]]] = []
    page_texts: Dict[int, str] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            try:
                page_texts[page_idx] = page.extract_text() or ""
            except Exception as exc:
                logger.warning(
                    "Text extraction failed on page %d of '%s': %s",
                    page_idx,
                    pdf_path.name,
                    exc,
                )
                page_texts[page_idx] = ""
            try:
                tables = page.extract_tables() or []
            except Exception as exc:
                logger.error("Table extraction failed on page %d of '%s': %s", page_idx, pdf_path.name, exc)
                continue
            page_tables.extend((page_idx, table) for table in tables)

    active_columns_by_width: Dict[int, Dict[str, int]] = {}
    records: List[FinancialRecord] = []
    channel_replicas: List[FinancialRecord] = []
    section_category: Optional[str] = None
    section_category_code: Optional[str] = None
    section_channels: Optional[Tuple[str, ...]] = None
    section_channel_code: Optional[str] = None
    heading_stack: List[Tuple[Optional[str], str]] = []
    previous_table_width: Optional[int] = None
    for page_idx, table in page_tables:
        if not table:
            continue
        width = len(table[0])
        if previous_table_width is not None and width != previous_table_width:
            section_category = None
            section_category_code = None
            section_channels = None
            section_channel_code = None
            heading_stack = []
        previous_table_width = width
        table_columns = _column_map(table)
        if table_columns:
            active_columns_by_width[width] = table_columns
        columns = active_columns_by_width.get(width, {})
        for row in table:
            cleaned = [_clean_cell(cell) for cell in row]
            if not any(cleaned):
                continue
            if any(cell.casefold() in {
                "hizmet türü",
                "asgari tutar",
                "asgari oran",
                "azami tutar",
                "azami oran",
                "açıklama",
                "güncelleme tarihi",
            } for cell in cleaned):
                continue

            raw_text = " | ".join(cell for cell in cleaned if cell)
            if re.search(r"çerez|tümünü kabul et", raw_text, re.IGNORECASE):
                recovered = _recover_cookie_overlay_fee_row(
                    raw_text,
                    page_texts.get(page_idx, ""),
                )
                if recovered is None:
                    continue
                description, fee, currency, source_updated_date = recovered
                if not any(
                    record.page == page_idx
                    and record.description == description
                    and record.channel == (section_channels[0] if section_channels else None)
                    for record in records
                ):
                    sec_title, sec_path = _section_context(heading_stack, _heading_code(description))
                    record = FinancialRecord(
                        bank=bank,
                        category=section_category,
                        channel=section_channels[0] if section_channels else None,
                        section_title=sec_title,
                        section_path=sec_path,
                        description=description,
                        currency=currency,
                        minimum_fee=fee,
                        maximum_fee=fee,
                        document_id=document_id,
                        filename=pdf_path.name,
                        page=page_idx,
                        publication_date=publication_date,
                        effective_date=effective_date,
                        source_updated_date=source_updated_date,
                        record_type="table_row",
                        raw_text=raw_text,
                    )
                    records.append(record)
                    if section_channels:
                        channel_replicas.extend(
                            record.model_copy(update={"channel": channel})
                            for channel in section_channels[1:]
                        )
                    logger.info(
                        "Recovered tariff fee row obscured by a cookie overlay: "
                        "document=%s page=%d description=%s",
                        document_id,
                        page_idx,
                        description,
                    )
                continue

            description = _row_description(cleaned, columns)
            if not description:
                continue
            row_code = next(
                (code for cell in cleaned if (code := _section_code(cell))),
                None,
            )
            if (
                section_category_code
                and row_code
                and row_code != section_category_code
                and not row_code.startswith(f"{section_category_code}.")
            ):
                section_category = None
                section_category_code = None
            if (
                section_channel_code
                and row_code
                and row_code != section_channel_code
                and not row_code.startswith(f"{section_channel_code}.")
            ):
                section_channels = None
                section_channel_code = None

            minimum_amounts = parse_monetary_amounts(_cell(cleaned, columns, "minimum_fee"))
            maximum_amounts = parse_monetary_amounts(_cell(cleaned, columns, "maximum_fee"))
            minimum_rates = parse_percentage_values(
                _cell(cleaned, columns, "minimum_percentage_fee")
            )
            maximum_rates = parse_percentage_values(
                _cell(cleaned, columns, "maximum_percentage_fee")
            )
            has_bounds = "minimum_fee" in columns or "maximum_fee" in columns
            percentage: Optional[Decimal] = None

            if has_bounds:
                currencies = list(dict.fromkeys(
                    [currency for _, currency in minimum_amounts]
                    + [currency for _, currency in maximum_amounts]
                ))
                if not currencies:
                    currencies = [None]
                amount_rows = [
                    (
                        next((amount for amount, curr in minimum_amounts if curr == currency), None),
                        next((amount for amount, curr in maximum_amounts if curr == currency), None),
                        currency,
                    )
                    for currency in currencies
                ]
                percentage_values = list(dict.fromkeys(minimum_rates + maximum_rates))
            else:
                description_index = next(
                    (index for index, cell in enumerate(cleaned) if cell == description),
                    None,
                )
                price_text = (
                    " | ".join(
                        cell
                        for index, cell in enumerate(cleaned)
                        if index != description_index and _is_financial_value_cell(cell)
                    )
                    if description_index is not None
                    else raw_text
                )
                amounts = list(dict.fromkeys(parse_monetary_amounts(price_text)))
                if not amounts:
                    amounts = [(None, None)]
                amount_rows = [(amount, None, currency) for amount, currency in amounts]
                percentage_values = parse_percentage_values(price_text)
                percentage = percentage_values[0] if percentage_values else None
                minimum_rates = []
                maximum_rates = []

            has_price = any(
                amount is not None or maximum is not None
                for amount, maximum, _ in amount_rows
            ) or bool(minimum_rates or maximum_rates or percentage_values)
            explicitly_free = bool(
                re.search(r"\b(ücretsiz|ücret alınmaz|ücret alınmayacaktır)\b", raw_text, re.IGNORECASE)
            )
            if not has_price and not explicitly_free:
                _update_heading_stack(heading_stack, description, row_code)
                category = _section_category(description)
                if category:
                    section_category = category
                    section_category_code = row_code
                channels = _section_channels(description)
                if channels and row_code:
                    section_channels = channels
                    section_channel_code = row_code
                continue

            sec_title, sec_path = _section_context(heading_stack, row_code or _heading_code(description))
            conditions = _cell(cleaned, columns, "conditions") or None
            source_updated_date = _source_date(
                _cell(cleaned, columns, "source_updated_date")
            ) or _source_date(raw_text)
            for minimum_fee, maximum_fee, currency in amount_rows:
                record = FinancialRecord(
                    bank=bank,
                    category=section_category,
                    channel=section_channels[0] if section_channels else None,
                    section_title=sec_title,
                    section_path=sec_path,
                    description=description,
                    fee=None if has_bounds else minimum_fee,
                    currency=currency,
                    minimum_fee=minimum_fee if has_bounds else None,
                    maximum_fee=maximum_fee if has_bounds else None,
                    percentage_fee=percentage,
                    minimum_percentage_fee=minimum_rates[0] if minimum_rates else None,
                    maximum_percentage_fee=maximum_rates[0] if maximum_rates else None,
                    conditions=conditions,
                    document_id=document_id,
                    filename=pdf_path.name,
                    page=page_idx,
                    publication_date=publication_date,
                    effective_date=effective_date,
                    source_updated_date=source_updated_date,
                    record_type="table_row",
                    raw_text=raw_text,
                )
                records.append(record)
                if section_channels:
                    channel_replicas.extend(
                        record.model_copy(update={"channel": channel})
                        for channel in section_channels[1:]
                    )
    return records + channel_replicas
