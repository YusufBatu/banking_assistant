from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from app.ingestion.normalizer import normalize_record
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


def test_table_extraction_maps_fee_bounds_conditions_and_update_date(tmp_path: Path):
    pdf_path = tmp_path / "tariff.pdf"
    pdf_path.write_bytes(b"mock pdf")
    page = MagicMock()
    page.extract_tables.return_value = [[
        [
            "Hizmet Türü",
            "",
            "Asgari Tutar",
            "Asgari Oran",
            "Azami Tutar",
            "Azami Oran",
            "Açıklama",
            "Güncelleme Tarihi",
            "",
        ],
        [
            "1.3.3",
            "Gayrinakdi kredi ücreti",
            "18.000 TL / 500 USD / 500 EUR",
            "",
            "30.000 TL / 600 USD / 600 EUR",
            "0,70%",
            "Dönemsel tahsil edilir.",
            "13.01.2026",
            "",
        ],
    ]]
    fake_pdf = MagicMock()
    fake_pdf.__enter__.return_value = fake_pdf
    fake_pdf.pages = [page]

    with patch("app.ingestion.table_extractor.pdfplumber.open", return_value=fake_pdf):
        records = extract_tables_as_records(pdf_path, bank="Akbank", document_id="akbank_v1")

    assert len(records) == 3
    assert [record.currency for record in records] == ["TRY", "USD", "EUR"]
    assert [record.minimum_fee for record in records] == [18000, 500, 500]
    assert [record.maximum_fee for record in records] == [30000, 600, 600]
    assert all(record.fee is None for record in records)
    assert all(record.minimum_percentage_fee is None for record in records)
    assert all(record.maximum_percentage_fee == Decimal("0.70") for record in records)
    assert all(record.conditions == "Dönemsel tahsil edilir." for record in records)
    assert all(record.source_updated_date == "2026-01-13" for record in records)
    assert normalize_record(records[0], 0).minimum_fee == Decimal("18000")
