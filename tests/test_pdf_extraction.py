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


def test_pdf_page_extraction_preserves_page_numbers_and_scanned_flags(tmp_path: Path):
    pdf_path = tmp_path / "pages.pdf"
    pdf_path.write_bytes(b"mock pdf")
    text_page = MagicMock()
    text_page.extract_text.return_value = "  Tarife metni  "
    scanned_page = MagicMock()
    scanned_page.extract_text.return_value = None
    fake_pdf = MagicMock()
    fake_pdf.__enter__.return_value = fake_pdf
    fake_pdf.pages = [text_page, scanned_page]

    with patch("app.ingestion.pdf_parser.pdfplumber.open", return_value=fake_pdf):
        pages = extract_pdf_pages(pdf_path)

    assert [(page.page_number, page.text, page.is_scanned) for page in pages] == [
        (1, "Tarife metni", False),
        (2, "", True),
    ]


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
            "Dönemsel tahsil edilir. Kredi kartından yapılan EFT işleminde ayrıca %1 nakit avans ücreti uygulanır.",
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
    assert all(record.percentage_fee is None for record in records)
    assert all(record.minimum_percentage_fee is None for record in records)
    assert all(record.maximum_percentage_fee == Decimal("0.70") for record in records)
    assert all(
        record.conditions
        == "Dönemsel tahsil edilir. Kredi kartından yapılan EFT işleminde ayrıca %1 nakit avans ücreti uygulanır."
        for record in records
    )
    assert all(record.source_updated_date == "2026-01-13" for record in records)
    assert normalize_record(records[0], 0).minimum_fee == Decimal("18000")


def test_table_section_category_takes_precedence_over_fast_condition(tmp_path: Path):
    pdf_path = tmp_path / "eft.pdf"
    pdf_path.write_bytes(b"mock pdf")
    page = MagicMock()
    page.extract_tables.return_value = [[
        [
            "Hizmet Türü",
            "Asgari Tutar",
            "Asgari Oran",
            "Azami Tutar",
            "Azami Oran",
            "Açıklama",
            "Güncelleme Tarihi",
        ],
        ["4.3.1 Elektronik Fon Transferi (EFT) Ücreti", "", "", "", "", "", ""],
        ["4.3.1.1 Mobil Bankacılık ve İnternet Bankacılığı", "", "", "", "", "", ""],
        [
            "4.3.1.1.1 8.300 TL ve Altı",
            "7,97 TL",
            "",
            "7,97 TL",
            "",
            "FAST sistemi üzerinden yapılan işlemler için de aynı ücret uygulanır.",
            "13.01.2026",
        ],
        ["3.6 Belge ve Bilgilendirme", "", "", "", "", "", ""],
        ["3.6.1 Basılı Ekstre Gönderimi", "49,99 TL", "", "49,99 TL", "", "", "05.03.2026"],
    ]]
    fake_pdf = MagicMock()
    fake_pdf.__enter__.return_value = fake_pdf
    fake_pdf.pages = [page]

    with patch("app.ingestion.table_extractor.pdfplumber.open", return_value=fake_pdf):
        records = extract_tables_as_records(pdf_path, bank="Akbank", document_id="akbank_v1")

    assert len(records) == 2
    assert records[0].category == "EFT"
    assert normalize_record(records[0], 0).category == "EFT"
    assert records[1].category is None
    assert normalize_record(records[1], 1).category == "Other Banking Fees"


def test_unmapped_table_uses_only_distinct_fee_cells_not_description_or_conditions(
    tmp_path: Path,
):
    pdf_path = tmp_path / "unmapped.pdf"
    pdf_path.write_bytes(b"mock pdf")
    page = MagicMock()
    page.extract_tables.return_value = [[
        [
            "4.3.1.1.1 8.300 TL ve Altı",
            "7,97 TL",
            "",
            "7,97 TL",
            "",
            "FAST işlemlerinde de aynı ücret uygulanır; kredi kartıyla ek %1 alınır.",
            "13.01.2026",
        ],
        [
            "4.3.1.1.2 8.300,01 - 399.000 TL arası",
            "15,96 TL",
            "",
            "15,96 TL",
            "",
            "FAST işlemlerinde de aynı ücret uygulanır.",
            "13.01.2026",
        ],
        [
            "4.3.1.1.3 399.000 TL üstü",
            "199,41 TL",
            "",
            "199,41 TL",
            "",
            "FAST işlemlerinde de aynı ücret uygulanır.",
            "13.01.2026",
        ],
    ]]
    fake_pdf = MagicMock()
    fake_pdf.__enter__.return_value = fake_pdf
    fake_pdf.pages = [page]

    with patch("app.ingestion.table_extractor.pdfplumber.open", return_value=fake_pdf):
        records = extract_tables_as_records(pdf_path, bank="Akbank", document_id="akbank_v1")

    assert len(records) == 3
    assert [record.fee for record in records] == [
        Decimal("7.97"),
        Decimal("15.96"),
        Decimal("199.41"),
    ]
    assert all(record.percentage_fee is None for record in records)


def test_financial_record_validates_page_metadata_and_decimal_fields():
    record_data = {
        "bank": "Akbank",
        "description": "EFT işlem ücreti",
        "fee": "12.50",
        "document_id": "akbank_v1",
        "filename": "tarife.pdf",
        "page": 2,
        "raw_text": "12,50 TL",
    }

    record = FinancialRecord(**record_data)

    assert record.page == 2
    assert record.fee == Decimal("12.50")
    with pytest.raises(ValueError):
        FinancialRecord(**{**record_data, "page": 0})
