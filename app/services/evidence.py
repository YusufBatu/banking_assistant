import re

from app.ingestion.schemas import FinancialRecord
from app.retrieval.hybrid_retriever import HybridSearchResult


_EXPLICIT_FREE_PATTERN = re.compile(
    r"\b(ücretsiz|ücret alınmaz|ücret alınmayacaktır)\b",
    re.IGNORECASE,
)


def record_from_search_result(result: HybridSearchResult) -> FinancialRecord:
    """Reconstruct a validated financial record from indexed metadata and text."""
    metadata = result.metadata
    return FinancialRecord.model_validate(
        {
            **metadata,
            "description": metadata.get("description") or result.text,
            "raw_text": result.text,
        }
    )


def has_fee_evidence(record: FinancialRecord) -> bool:
    """Require an explicit monetary field or a tariff statement that a fee is free."""
    if any(
        value is not None
        for value in (
            record.fee,
            record.minimum_fee,
            record.maximum_fee,
            record.percentage_fee,
            record.minimum_percentage_fee,
            record.maximum_percentage_fee,
        )
    ):
        return True
    return bool(_EXPLICIT_FREE_PATTERN.search(f"{record.description} {record.raw_text}"))
