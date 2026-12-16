from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.core.config import settings
from app.ingestion.normalizer import normalize_bank_name, normalize_date, normalize_record
from app.ingestion.schemas import FinancialRecord
from app.ingestion.table_extractor import extract_tables_as_records

logger = logging.getLogger(__name__)


class DocumentManager:
    """Manages document registry, versioned ingestion, deduplication, and deletion."""

    def __init__(
        self,
        raw_dir: Optional[Path] = None,
        processed_dir: Optional[Path] = None,
        on_delete_vectors: Optional[Callable[[str], None]] = None,
        on_rebuild_bm25: Optional[Callable[[], None]] = None,
        on_index_records: Optional[Callable[[Sequence[FinancialRecord]], object]] = None,
    ) -> None:
        self.raw_dir = raw_dir or settings.data_raw_dir
        self.processed_dir = processed_dir or settings.data_processed_dir
        self.registry_path = self.raw_dir / "document_registry.json"
        self.on_delete_vectors = on_delete_vectors
        self.on_rebuild_bm25 = on_rebuild_bm25
        self.on_index_records = on_index_records

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_file_hash(file_path: Path) -> str:
        return hashlib.sha256(file_path.read_bytes()).hexdigest()

    def load_registry(self) -> List[Dict[str, Any]]:
        if not self.registry_path.exists():
            return []
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def save_registry(self, entries: List[Dict[str, Any]]) -> None:
        self.registry_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")

    def ingest_pdf(
        self,
        pdf_path: Path,
        bank_name: str,
        document_version: str = "v1",
        publication_date: Optional[str] = None,
        effective_date: Optional[str] = None,
        source_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ingest a PDF if its SHA-256 hash is not already registered, preserving versions."""
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        file_hash = self.compute_file_hash(pdf_path)
        registry = self.load_registry()

        existing_entry = None
        for entry in registry:
            if entry.get("file_hash") == file_hash:
                existing_entry = entry
                processed_path = Path(
                    entry.get("processed_path") or (self.processed_dir / f"{entry['document_id']}.json")
                )
                if processed_path.exists():
                    logger.info("Duplicate document skipped: %s (hash=%s)", pdf_path.name, file_hash[:12])
                    return {"status": "duplicate", "document_id": entry["document_id"], "record_count": 0}
                break

        norm_bank = normalize_bank_name(
            (existing_entry or {}).get("bank_name") or bank_name
        )
        slug_bank = norm_bank.lower().replace(" ", "_")
        document_version = (existing_entry or {}).get("document_version") or document_version
        doc_id = (existing_entry or {}).get("document_id") or (
            f"{slug_bank}_{document_version}_{file_hash[:8]}"
        )
        publication_date = publication_date or (existing_entry or {}).get("publication_date")
        effective_date = effective_date or (existing_entry or {}).get("effective_date")
        source_url = source_url or (existing_entry or {}).get("source_url")

        raw_records = extract_tables_as_records(
            pdf_path=pdf_path,
            bank=norm_bank,
            document_id=doc_id,
            publication_date=normalize_date(publication_date),
            effective_date=normalize_date(effective_date),
        )
        normalized: List[FinancialRecord] = [
            normalize_record(rec.model_copy(update={"document_id": doc_id}), idx)
            for idx, rec in enumerate(raw_records)
        ]
        if not normalized:
            raise ValueError(f"No financial table records could be extracted from: {pdf_path}")

        processed_path = self.processed_dir / f"{doc_id}.json"
        processed_payload = [
            {"record_id": f"{doc_id}_{idx}", **rec.model_dump(mode="json")}
            for idx, rec in enumerate(normalized)
        ]
        registry_entry = {
            **(existing_entry or {}),
            "document_id": doc_id,
            "bank_name": norm_bank,
            "filename": pdf_path.name,
            "raw_path": str(pdf_path),
            "processed_path": str(processed_path),
            "source_url": source_url,
            "publication_date": normalize_date(publication_date),
            "effective_date": normalize_date(effective_date),
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "document_version": document_version,
            "file_hash": file_hash,
            "record_count": len(normalized),
        }
        index_callback_started = False
        try:
            processed_path.write_text(
                json.dumps(processed_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            updated_registry = [
                registry_entry if entry.get("document_id") == doc_id else entry
                for entry in registry
            ]
            if existing_entry is None:
                updated_registry.append(registry_entry)
            self.save_registry(updated_registry)
            if self.on_index_records is not None:
                index_callback_started = True
                self.on_index_records(normalized)
        except Exception as exc:
            rollback_errors: List[str] = []
            if processed_path.exists():
                try:
                    processed_path.unlink()
                except OSError as rollback_exc:
                    rollback_errors.append(f"processed file cleanup failed: {rollback_exc}")
            try:
                self.save_registry(registry)
            except OSError as rollback_exc:
                rollback_errors.append(f"registry rollback failed: {rollback_exc}")
            if index_callback_started and self.on_delete_vectors is not None:
                try:
                    self.on_delete_vectors(doc_id)
                except Exception as rollback_exc:
                    rollback_errors.append(f"index cleanup failed: {rollback_exc}")
            if index_callback_started and self.on_rebuild_bm25 is not None:
                try:
                    self.on_rebuild_bm25()
                except Exception as rollback_exc:
                    rollback_errors.append(f"BM25 rebuild failed: {rollback_exc}")
            if rollback_errors:
                raise RuntimeError(
                    "Document ingestion failed and rollback was incomplete: "
                    + "; ".join(rollback_errors)
                ) from exc
            raise
        return {
            "status": "reprocessed" if existing_entry is not None else "ingested",
            "document_id": doc_id,
            "record_count": len(normalized),
        }

    def reprocess_missing_documents(self) -> int:
        """Create processed records and indexes for registry PDFs not yet ingested."""
        reprocessed_count = 0
        for entry in self.load_registry():
            document_id = entry.get("document_id")
            filename = entry.get("filename")
            bank_name = entry.get("bank_name")
            if not document_id or not filename or not bank_name:
                raise ValueError(f"Document registry entry is missing required fields: {entry!r}")

            processed_path = Path(
                entry.get("processed_path") or (self.processed_dir / f"{document_id}.json")
            )
            if processed_path.exists():
                continue

            if entry.get("raw_path"):
                pdf_path = Path(entry["raw_path"])
            else:
                bank_slug = normalize_bank_name(bank_name).lower().replace(" ", "_")
                pdf_path = self.raw_dir / bank_slug / Path(filename).name
            if not pdf_path.exists():
                raise FileNotFoundError(
                    f"Raw PDF for registered document '{document_id}' was not found: {pdf_path}"
                )

            expected_hash = entry.get("file_hash")
            actual_hash = self.compute_file_hash(pdf_path)
            if expected_hash and actual_hash != expected_hash:
                raise ValueError(
                    f"Raw PDF hash does not match registry entry for document '{document_id}'."
                )

            result = self.ingest_pdf(
                pdf_path=pdf_path,
                bank_name=bank_name,
                document_version=entry.get("document_version") or "v1",
                publication_date=entry.get("publication_date"),
                effective_date=entry.get("effective_date"),
                source_url=entry.get("source_url"),
            )
            if result["status"] == "reprocessed":
                reprocessed_count += 1
        return reprocessed_count

    def delete_document(self, document_id: str, delete_raw_file: bool = False) -> bool:
        """Remove a document's processed records, registry entry, and vector/BM25 indexes."""
        registry = self.load_registry()
        target = next((e for e in registry if e.get("document_id") == document_id), None)
        if target is None:
            return False

        if self.on_delete_vectors is not None:
            self.on_delete_vectors(document_id)
        if self.on_rebuild_bm25 is not None:
            self.on_rebuild_bm25()

        processed_path = Path(target.get("processed_path") or (self.processed_dir / f"{document_id}.json"))
        if processed_path.exists():
            processed_path.unlink()

        if delete_raw_file:
            if target.get("raw_path"):
                raw_path = Path(target["raw_path"])
            elif target.get("bank_name") and target.get("filename"):
                bank_slug = normalize_bank_name(target["bank_name"]).lower().replace(" ", "_")
                raw_path = self.raw_dir / bank_slug / Path(target["filename"]).name
            else:
                raise ValueError(
                    f"Cannot locate the raw PDF for document '{document_id}' in the registry."
                )
            if raw_path.exists():
                raw_path.unlink()

        updated = [e for e in registry if e.get("document_id") != document_id]
        self.save_registry(updated)
        return True
