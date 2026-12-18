from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import chromadb
from chromadb.errors import NotFoundError

from app.core.config import settings
from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.schemas import FinancialRecord
from app.retrieval.filters import SearchFilters
from app.retrieval.record_utils import record_metadata, record_text


@dataclass(frozen=True)
class VectorSearchResult:
    """A retrieved record with its source metadata and distance."""

    record_id: str
    text: str
    metadata: Dict[str, Any]
    distance: float


class ChromaVectorStore:
    """Persistent vector index for normalized financial records."""

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        persist_directory: Optional[Path] = None,
        collection_name: str = "financial_records",
    ) -> None:
        self.embedding_service = embedding_service or EmbeddingService()
        self.persist_directory = persist_directory or settings.chroma_db_dir
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection = None

    def _get_collection(self):
        if self._collection is not None:
            return self._collection

        model_name = self.embedding_service.model_name
        dimension = self.embedding_service.embedding_dimension
        expected_metadata = {
            "embedding_model_name": model_name,
            "embedding_dimension": dimension,
            "hnsw:space": "cosine",
        }
        collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata=expected_metadata,
        )
        for key, expected_value in expected_metadata.items():
            actual_value = (collection.metadata or {}).get(key)
            if actual_value != expected_value:
                raise ValueError(
                    f"Chroma collection '{self.collection_name}' uses incompatible "
                    f"{key}={actual_value!r}; expected {expected_value!r}. "
                    "Rebuild the collection before using a different embedding model."
                )

        self._collection = collection
        return collection

    def index_records(self, records: Sequence[FinancialRecord]) -> int:
        """Upsert one document's records and remove records no longer in that document."""
        if not records:
            return 0

        document_ids = {record.document_id for record in records}
        if len(document_ids) != 1:
            raise ValueError("All records in one indexing operation must share a document_id.")

        document_id = records[0].document_id
        texts = [record_text(record) for record in records]
        metadatas = [record_metadata(record) for record in records]
        collection = self._get_collection()
        embeddings = self.embedding_service.embed_documents(texts)
        if len(embeddings) != len(records):
            raise ValueError("Embedding service returned a different number of vectors than records.")

        dimension = self.embedding_service.embedding_dimension
        if any(len(embedding) != dimension for embedding in embeddings):
            raise ValueError(f"Every document embedding must have dimension {dimension}.")

        record_ids = [f"{document_id}_{index}" for index in range(len(records))]
        existing_ids = collection.get(where={"document_id": document_id})["ids"]
        collection.upsert(
            ids=record_ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        stale_ids = set(existing_ids).difference(record_ids)
        if stale_ids:
            collection.delete(ids=sorted(stale_ids))
        return len(records)

    def document_is_current(self, records: Sequence[FinancialRecord]) -> bool:
        """Check whether persisted documents and metadata match current records."""
        if not records:
            return False
        document_ids = {record.document_id for record in records}
        if len(document_ids) != 1:
            raise ValueError("All records in one document check must share a document_id.")

        document_id = records[0].document_id
        existing = self._get_collection().get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
        indexed = {
            record_id: (text, metadata)
            for record_id, text, metadata in zip(
                existing["ids"],
                existing["documents"],
                existing["metadatas"],
            )
        }
        expected = {
            f"{document_id}_{index}": (record_text(record), record_metadata(record))
            for index, record in enumerate(records)
        }
        return indexed == expected

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        bank: Optional[str] = None,
        category: Optional[str] = None,
        channel: Optional[str] = None,
        document_id: Optional[str] = None,
        effective_date: Optional[str] = None,
        effective_date_from: Optional[str] = None,
        effective_date_to: Optional[str] = None,
        source_updated_date: Optional[str] = None,
        source_updated_date_from: Optional[str] = None,
        source_updated_date_to: Optional[str] = None,
    ) -> List[VectorSearchResult]:
        """Search semantically, optionally restricting results by record metadata."""
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty.")
        if limit < 1:
            raise ValueError("Search limit must be at least 1.")

        filters = SearchFilters(
            bank=bank,
            category=category,
            channel=channel,
            document_id=document_id,
            effective_date=effective_date,
            effective_date_from=effective_date_from,
            effective_date_to=effective_date_to,
            source_updated_date=source_updated_date,
            source_updated_date_from=source_updated_date_from,
            source_updated_date_to=source_updated_date_to,
        )

        collection = self._get_collection()
        query_embedding = self.embedding_service.embed_query(query)
        dimension = self.embedding_service.embedding_dimension
        if len(query_embedding) != dimension:
            raise ValueError(f"Query embedding must have dimension {dimension}.")

        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=limit,
            where=filters.to_chroma_where(),
            include=["documents", "metadatas", "distances"],
        )
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        return [
            VectorSearchResult(
                record_id=record_id,
                text=text,
                metadata=metadata,
                distance=float(distance),
            )
            for record_id, text, metadata, distance in zip(ids, documents, metadatas, distances)
        ]

    def delete_document(self, document_id: str) -> int:
        """Delete every indexed record belonging to a document."""
        try:
            collection = self._client.get_collection(name=self.collection_name)
        except NotFoundError:
            return 0

        existing_ids = collection.get(where={"document_id": document_id})["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)
        if self._collection is None:
            self._collection = collection
        return len(existing_ids)

    def has_document(self, document_id: str) -> bool:
        """Check whether a document is indexed without loading the embedding model."""
        try:
            collection = self._client.get_collection(name=self.collection_name)
        except NotFoundError:
            return False
        return bool(collection.get(where={"document_id": document_id})["ids"])
