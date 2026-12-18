from decimal import Decimal
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.ingestion.document_manager import DocumentManager
from app.ingestion.normalizer import (
    normalize_bank_name,
    normalize_category,
    normalize_channel,
    normalize_date,
    normalize_record,
    parse_monetary_amounts,
    parse_monetary_value,
)
from app.ingestion.schemas import FinancialRecord


def test_normalizers():
    assert normalize_bank_name("garanti bbva") == "Garanti BBVA"
    assert normalize_bank_name("akbank") == "Akbank"
    assert normalize_category("Mobil EFT İşlem Ücreti") == "EFT"
    assert normalize_channel("Akbank Mobil üzerinden") == "Mobile"
    assert normalize_date("16.12.2026") == "2026-12-16"
    assert normalize_date("1.11.2025") == "2025-11-01"


def test_normalize_date_rejects_invalid_calendar_dates():
    import pytest

    with pytest.raises(ValueError, match="Invalid date"):
        normalize_date("31.02.2026")


def test_parse_monetary_value():
    fee, curr, pct = parse_monetary_value("1.250,50 TL")
    assert fee == Decimal("1250.50")
    assert curr == "TRY"
    assert pct is None

    fee2, curr2, pct2 = parse_monetary_value("%1,50")
    assert fee2 is None
    assert pct2 == Decimal("1.50")
    assert parse_monetary_value("10.000 TL")[0] == Decimal("10000")
    assert parse_monetary_amounts("18.000 TL / 500 USD / 500 EUR") == [
        (Decimal("18000"), "TRY"),
        (Decimal("500"), "USD"),
        (Decimal("500"), "EUR"),
    ]


def test_normalization_does_not_promote_condition_percentage_to_fee_rate():
    record = FinancialRecord(
        bank="Garanti BBVA",
        description="8.300 TL ve altı",
        minimum_fee=Decimal("7.97"),
        maximum_fee=Decimal("7.97"),
        currency="TRY",
        document_id="garanti_v1",
        filename="tarife.pdf",
        page=2,
        raw_text=(
            "7.97 TL | 7.97 TL | Kredi kartından yapılan EFT işlemine "
            "ek olarak %1 nakit avans ücreti uygulanır."
        ),
    )

    normalized = normalize_record(record, 0)

    assert normalized.minimum_fee == Decimal("7.97")
    assert normalized.maximum_fee == Decimal("7.97")
    assert normalized.percentage_fee is None


def test_normalization_does_not_infer_channel_from_unrelated_raw_text():
    record = FinancialRecord(
        bank="Akbank",
        description="4.3.1.3.1 8.300 TL ve Altı",
        document_id="akbank_v1",
        filename="tarife.pdf",
        page=14,
        raw_text="8.300 TL ve Altı | Akbank Mobil'e Giriş",
    )

    assert normalize_record(record, 0).channel is None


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
    on_index = MagicMock()
    mgr = DocumentManager(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        on_delete_vectors=on_vec,
        on_rebuild_bm25=on_bm25,
        on_index_records=on_index,
    )

    with patch("app.ingestion.document_manager.extract_tables_as_records", return_value=fake_records):
        res1 = mgr.ingest_pdf(pdf_file, bank_name="akbank", document_version="v1")
        assert res1["status"] == "ingested"
        assert res1["record_count"] == 1

        res_dup = mgr.ingest_pdf(pdf_file, bank_name="akbank", document_version="v2")
        assert res_dup["status"] == "duplicate"

    doc_id = res1["document_id"]
    assert (proc_dir / f"{doc_id}.json").exists()
    indexed_records = on_index.call_args.args[0]
    assert indexed_records[0].document_id == doc_id

    deleted = mgr.delete_document(doc_id, delete_raw_file=True)
    assert deleted is True
    assert not (proc_dir / f"{doc_id}.json").exists()
    assert not pdf_file.exists()
    on_vec.assert_called_once_with(doc_id)
    on_bm25.assert_called_once()


def test_delete_uses_bank_folder_for_legacy_registry_entries(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    bank_dir = raw_dir / "akbank"
    bank_dir.mkdir(parents=True)
    processed_dir.mkdir()
    pdf_file = bank_dir / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    (raw_dir / "document_registry.json").write_text(
        '[{"document_id":"akbank_v1","bank_name":"Akbank","filename":"sample.pdf"}]',
        encoding="utf-8",
    )
    manager = DocumentManager(raw_dir=raw_dir, processed_dir=processed_dir)

    assert manager.delete_document("akbank_v1", delete_raw_file=True)
    assert not pdf_file.exists()


def test_reprocesses_registered_pdf_without_processed_records(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    bank_dir = raw_dir / "akbank"
    bank_dir.mkdir(parents=True)
    pdf_file = bank_dir / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 legacy")
    digest = DocumentManager.compute_file_hash(pdf_file)
    (raw_dir / "document_registry.json").write_text(
        json.dumps(
            [{
                "document_id": "akbank_v1",
                "bank_name": "Akbank",
                "filename": "sample.pdf",
                "file_hash": digest,
                "document_version": "v1",
            }]
        ),
        encoding="utf-8",
    )
    fake_records = [
        FinancialRecord(
            bank="Akbank",
            description="Mobil FAST",
            document_id="temporary",
            filename="sample.pdf",
            page=1,
            raw_text="Mobil FAST | 10,00 TL",
        )
    ]
    on_index = MagicMock()
    manager = DocumentManager(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        on_index_records=on_index,
    )

    with patch("app.ingestion.document_manager.extract_tables_as_records", return_value=fake_records):
        assert manager.reprocess_missing_documents() == 1

    processed_path = processed_dir / "akbank_v1.json"
    assert processed_path.exists()
    saved_records = json.loads(processed_path.read_text(encoding="utf-8"))
    assert saved_records[0]["document_id"] == "akbank_v1"
    on_index.assert_called_once()
