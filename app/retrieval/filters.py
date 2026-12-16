from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.retrieval.record_utils import date_ordinal


@dataclass(frozen=True)
class SearchFilters:
    bank: Optional[str] = None
    category: Optional[str] = None
    channel: Optional[str] = None
    document_id: Optional[str] = None
    effective_date: Optional[str] = None
    effective_date_from: Optional[str] = None
    effective_date_to: Optional[str] = None
    source_updated_date: Optional[str] = None
    source_updated_date_from: Optional[str] = None
    source_updated_date_to: Optional[str] = None

    def __post_init__(self) -> None:
        date_fields = (
            "effective_date",
            "effective_date_from",
            "effective_date_to",
            "source_updated_date",
            "source_updated_date_from",
            "source_updated_date_to",
        )
        for field_name in date_fields:
            value = getattr(self, field_name)
            if value is not None:
                date_ordinal(value, field_name)
        for prefix in ("effective_date", "source_updated_date"):
            start = getattr(self, f"{prefix}_from")
            end = getattr(self, f"{prefix}_to")
            if start is not None and end is not None and start > end:
                raise ValueError(f"{prefix}_from cannot be later than {prefix}_to.")

    def matches(self, metadata: Dict[str, Any]) -> bool:
        for key in (
            "bank",
            "category",
            "channel",
            "document_id",
            "effective_date",
            "source_updated_date",
        ):
            expected = getattr(self, key)
            if expected is not None and metadata.get(key) != expected:
                return False

        for prefix in ("effective_date", "source_updated_date"):
            ordinal = metadata.get(f"{prefix}_ordinal")
            start = getattr(self, f"{prefix}_from")
            end = getattr(self, f"{prefix}_to")
            if start is not None and (
                ordinal is None or ordinal < date_ordinal(start, f"{prefix}_from")
            ):
                return False
            if end is not None and (
                ordinal is None or ordinal > date_ordinal(end, f"{prefix}_to")
            ):
                return False
        return True

    def to_chroma_where(self) -> Optional[Dict[str, Any]]:
        clauses: List[Dict[str, Any]] = []
        exact_fields = (
            "bank",
            "category",
            "channel",
            "document_id",
            "effective_date",
            "source_updated_date",
        )
        for key in exact_fields:
            value = getattr(self, key)
            if value is not None:
                clauses.append({key: value})
        for prefix in ("effective_date", "source_updated_date"):
            start = getattr(self, f"{prefix}_from")
            end = getattr(self, f"{prefix}_to")
            if start is not None:
                clauses.append(
                    {
                        f"{prefix}_ordinal": {
                            "$gte": date_ordinal(start, f"{prefix}_from")
                        }
                    }
                )
            if end is not None:
                clauses.append(
                    {
                        f"{prefix}_ordinal": {
                            "$lte": date_ordinal(end, f"{prefix}_to")
                        }
                    }
                )
        if len(clauses) == 1:
            return clauses[0]
        if clauses:
            return {"$and": clauses}
        return None
