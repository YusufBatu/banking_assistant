import logging
from pathlib import Path
import re
from typing import List, Optional
import pdfplumber

from app.ingestion.schemas import FinancialRecord

logger = logging.getLogger(__name__)


def _clean_cell(cell: Optional[str]) -> str:
    """Normalize whitespace and line breaks inside a table cell."""
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell)).strip()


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

    records: List[FinancialRecord] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            try:
                tables = page.extract_tables() or []
            except Exception as exc:
                logger.error("Table extraction failed on page %d of '%s': %s", page_idx, pdf_path.name, exc)
                continue

            for table in tables:
                for row in table:
                    cleaned = [_clean_cell(c) for c in row]
                    non_empty = [c for c in cleaned if c]
                    if not non_empty:
                        continue

                    raw_text = " | ".join(non_empty)
                    description = non_empty[1] if len(non_empty) >= 2 and re.match(r"^\d+(\.\d+)+$", non_empty[0]) else non_empty[0]

                    records.append(
                        FinancialRecord(
                            bank=bank,
                            description=description,
                            document_id=document_id,
                            filename=pdf_path.name,
                            page=page_idx,
                            publication_date=publication_date,
                            effective_date=effective_date,
                            record_type="table_row",
                            raw_text=raw_text,
                        )
                    )
    return records
