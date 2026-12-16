from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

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
    ) -> None:
        self.raw_dir = raw_dir or settings.data_raw_dir
        self.processed_dir = processed_dir or settings.data_processed_dir
        self.registry_path = self.raw_dir / "document_registry.json"
        self.on_delete_vectors = on_delete_vectors
        self.on_rebuild_bm25 = on_rebuild_bm25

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

        for entry in registry:
            if entry.get("file_hash") == file_hash:
                logger.info("Duplicate document skipped: %s (hash=%s)", pdf_path.name, file_hash[:12])
                return {"status": "duplicate", "document_id": entry["document_id"], "record_count": 0}

        norm_bank = normalize_bank_name(bank_name)
        slug_bank = norm_bank.lower().replace(" ", "_")
        doc_id = f"{slug_bank}_{document_version}_{file_hash[:8]}"

        raw_records = extract_tables_as_records(
            pdf_path=pdf_path,
            bank=norm_bank,
            document_id=doc_id,
            publication_date=normalize_date(publication_date),
            effective_date=normalize_date(effective_date),
        )
        normalized: List[FinancialRecord] = [
            normalize_record(rec, idx) for idx, rec in enumerate(raw_records)
        ]

        processed_path = self.processed_dir / f"{doc_id}.json"
        processed_payload = [
            {"record_id": f"{doc_id}_{idx}", **rec.model_dump(mode="json")}
            for idx, rec in enumerate(normalized)
        ]
        processed_path.write_text(json.dumps(processed_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        registry.append(
            {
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
        )
        self.save_registry(registry)
        return {"status": "ingested", "document_id": doc_id, "record_count": len(normalized)}

    def delete_document(self, document_id: str, delete_raw_file: bool = False) -> bool:
        """Remove a document's processed records, registry entry, and vector/BM25 indexes."""
        registry = self.load_registry()
        target = next((e for e in registry if e.get("document_id") == document_id), None)
        if target is None:
            return False

        processed_path = Path(target.get("processed_path") or (self.processed_dir / f"{document_id}.json"))
        if processed_path.exists():
            processed_path.unlink()

        if delete_raw_file and target.get("raw_path"):
            raw_path = Path(target["raw_path"])
            if raw_path.exists():
                raw_path.unlink()

        if self.on_delete_vectors is not None:
            self.on_delete_vectors(document_id)
        if self.on_rebuild_bm25 is not None:
            self.on_rebuild_bm25()

        updated = [e for e in registry if e.get("document_id") != document_id]
        self.save_registry(updated)
        return True
