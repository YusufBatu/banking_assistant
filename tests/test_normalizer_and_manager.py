from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.ingestion.document_manager import DocumentManager
from app.ingestion.normalizer import (
    normalize_bank_name,
    normalize_category,
    normalize_channel,
    normalize_date,
    parse_monetary_value,
)
from app.ingestion.schemas import FinancialRecord


def test_normalizers():
    assert normalize_bank_name("garanti bbva") == "Garanti BBVA"
    assert normalize_bank_name("akbank") == "Akbank"
    assert normalize_category("Mobil EFT İşlem Ücreti") == "EFT"
    assert normalize_channel("Akbank Mobil üzerinden") == "Mobile"
    assert normalize_date("16.12.2026") == "2026-12-16"


def test_parse_monetary_value():
    fee, curr, pct = parse_monetary_value("1.250,50 TL")
    assert fee == Decimal("1250.50")
    assert curr == "TRY"
    assert pct is None

    fee2, curr2, pct2 = parse_monetary_value("%1,50")
    assert fee2 is None
    assert pct2 == Decimal("1.50")


def test_document_manager_dedup_versioning_and_delete(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()
    pdf_file = raw_dir / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake content")

    fake_records = [
        FinancialRecord(
            bank="Akbank",
            description="Mobil EFT",
            document_id="temp",
            filename="sample.pdf",
            page=1,
            raw_text="Mobil EFT | 10,00 TL",
        )
    ]

    on_vec = MagicMock()
    on_bm25 = MagicMock()
    mgr = DocumentManager(raw_dir=raw_dir, processed_dir=proc_dir, on_delete_vectors=on_vec, on_rebuild_bm25=on_bm25)

    with patch("app.ingestion.document_manager.extract_tables_as_records", return_value=fake_records):
        res1 = mgr.ingest_pdf(pdf_file, bank_name="akbank", document_version="v1")
        assert res1["status"] == "ingested"
        assert res1["record_count"] == 1

        res_dup = mgr.ingest_pdf(pdf_file, bank_name="akbank", document_version="v2")
        assert res_dup["status"] == "duplicate"

    doc_id = res1["document_id"]
    assert (proc_dir / f"{doc_id}.json").exists()

    deleted = mgr.delete_document(doc_id, delete_raw_file=True)
    assert deleted is True
    assert not (proc_dir / f"{doc_id}.json").exists()
    assert not pdf_file.exists()
    on_vec.assert_called_once_with(doc_id)
    on_bm25.assert_called_once()
