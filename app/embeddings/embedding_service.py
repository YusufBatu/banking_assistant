import logging
import time
from typing import Any, Dict, List, Optional

import torch
from sentence_transformers import SentenceTransformer

from app.core.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating Turkish text embeddings with Bilge-embedding-1B."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        self.model_name = model_name or settings.embedding_model_name
        self.requested_device = (device or settings.embedding_device).lower()
        self.batch_size = batch_size or settings.embedding_batch_size
        self.active_device: str = "cpu"
        self._model: Optional[SentenceTransformer] = None

    def _resolve_device(self) -> str:
        if self.requested_device == "cuda" and torch.cuda.is_available():
            return "cuda"
        if self.requested_device == "cuda":
            logger.warning("CUDA requested but not available; falling back to CPU.")
        return "cpu"

    def load(self) -> SentenceTransformer:
        """Load the embedding model once, falling back to CPU on CUDA OOM."""
        if self._model is not None:
            return self._model

        target_device = self._resolve_device()
        start = time.perf_counter()
        try:
            logger.info("Loading embedding model '%s' on device '%s'...", self.model_name, target_device)
            self._model = SentenceTransformer(
                self.model_name,
                device=target_device,
                trust_remote_code=True,
            )
            self.active_device = target_device
        except RuntimeError as exc:
            if target_device == "cuda":
                logger.warning("CUDA load failed (%s); falling back to CPU.", exc)
                torch.cuda.empty_cache()
                self._model = SentenceTransformer(
                    self.model_name,
                    device="cpu",
                    trust_remote_code=True,
                )
                self.active_device = "cpu"
            else:
                raise

        elapsed = time.perf_counter() - start
        logger.info("Embedding model loaded on '%s' in %.2fs.", self.active_device, elapsed)
        return self._model

    @property
    def embedding_dimension(self) -> int:
        model = self.load()
        dim = model.get_sentence_embedding_dimension()
        if dim is None:
            raise ValueError("Model did not report an embedding dimension.")
        return int(dim)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate document-side embeddings using the model's document encoder."""
        if not texts:
            return []
        model = self.load()
        embeddings = model.encode_document(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Generate a query-side embedding using the model's query encoder."""
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty.")
        model = self.load()
        embeddings = model.encode_query(
            [query],
            batch_size=1,
            show_progress_bar=False,
        )
        return embeddings[0].tolist()

    def get_memory_stats(self) -> Dict[str, Any]:
        """Return current CUDA VRAM stats if CUDA is available."""
        stats: Dict[str, Any] = {"active_device": self.active_device, "cuda_available": torch.cuda.is_available()}
        if torch.cuda.is_available():
            stats["vram_allocated_mb"] = round(torch.cuda.memory_allocated() / (1024**2), 2)
            stats["vram_reserved_mb"] = round(torch.cuda.memory_reserved() / (1024**2), 2)
        return stats
