from pathlib import Path
import pytest

from app.ingestion.pdf_parser import extract_pdf_pages
from app.ingestion.schemas import FinancialRecord
from app.ingestion.table_extractor import _clean_cell, extract_tables_as_records


def test_clean_cell_handles_none_and_multiline():
    assert _clean_cell(None) == ""
    assert _clean_cell("  EFT\n  Ücreti  ") == "EFT Ücreti"


def test_financial_record_preserves_none_values():
    rec = FinancialRecord(
        bank="Akbank",
        description="Mobil EFT",
        document_id="akbank_v1",
        filename="test.pdf",
        page=1,
        raw_text="Mobil EFT | 0 TL",
    )
    assert rec.fee is None
    assert rec.minimum_fee is None
    assert rec.maximum_fee is None


def test_missing_pdf_raises():
    with pytest.raises(FileNotFoundError):
        extract_pdf_pages(Path("data/raw/nonexistent.pdf"))
    with pytest.raises(FileNotFoundError):
        extract_tables_as_records(Path("data/raw/nonexistent.pdf"), bank="Akbank", document_id="x")
