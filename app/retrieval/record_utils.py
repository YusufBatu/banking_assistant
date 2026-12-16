from datetime import date
from decimal import Decimal
from typing import Any, Dict

from app.ingestion.schemas import FinancialRecord


def date_ordinal(value: str, field_name: str) -> int:
    try:
        return date.fromisoformat(value).toordinal()
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO date (YYYY-MM-DD).") from exc


def record_text(record: FinancialRecord) -> str:
    raw_text = record.raw_text.strip()
    description = record.description.strip()
    if raw_text and description.casefold() not in raw_text.casefold():
        return f"{description}\n{raw_text}"
    return raw_text or description


def record_metadata(record: FinancialRecord) -> Dict[str, Any]:
    values = record.model_dump(mode="python")
    metadata: Dict[str, Any] = {}
    for key, value in values.items():
        if value is None or key in {"description", "raw_text"}:
            continue
        if isinstance(value, Decimal):
            metadata[key] = format(value, "f")
        elif isinstance(value, (str, int, float, bool)):
            metadata[key] = value
        else:
            metadata[key] = str(value)
    if record.effective_date is not None:
        metadata["effective_date_ordinal"] = date_ordinal(record.effective_date, "effective_date")
    if record.source_updated_date is not None:
        metadata["source_updated_date_ordinal"] = date_ordinal(
            record.source_updated_date,
            "source_updated_date",
        )
    return metadata
