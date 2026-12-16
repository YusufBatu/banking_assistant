import math
import os
from pathlib import Path

import pytest

from app.core.config import settings
from app.embeddings.embedding_service import EmbeddingService


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_MODEL_INTEGRATION") != "1",
    reason="Set RUN_MODEL_INTEGRATION=1 to load the local embedding model.",
)
def test_local_embedding_model_encodes_documents_and_queries():
    model_path = Path(settings.embedding_model_name)
    if not model_path.is_dir():
        pytest.skip(f"Local model directory is not available: {model_path}")

    service = EmbeddingService(
        model_name=str(model_path),
        device=settings.embedding_device,
        batch_size=1,
    )
    document_vectors = service.embed_documents(["EFT işlem ücreti"])
    query_vector = service.embed_query("EFT ücreti ne kadar?")

    assert len(document_vectors) == 1
    assert len(document_vectors[0]) == service.embedding_dimension
    assert len(query_vector) == service.embedding_dimension
    assert all(math.isfinite(value) for value in document_vectors[0])
    assert all(math.isfinite(value) for value in query_vector)
