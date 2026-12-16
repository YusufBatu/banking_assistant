from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from app.embeddings.embedding_service import EmbeddingService


def test_embedding_service_unit_mocked():
    mock_model = MagicMock()
    mock_model.get_sentence_embedding_dimension.return_value = 2048
    mock_model.encode_document.return_value = np.ones((2, 2048), dtype=np.float32)
    mock_model.encode_query.return_value = np.ones((1, 2048), dtype=np.float32)

    with patch("app.embeddings.embedding_service.SentenceTransformer", return_value=mock_model):
        service = EmbeddingService(model_name="./Bilge-embedding-1B", device="cpu", batch_size=1)
        assert service.embedding_dimension == 2048

        doc_vecs = service.embed_documents(["Mobil EFT ücreti", "Şube EFT ücreti"])
        assert len(doc_vecs) == 2
        assert len(doc_vecs[0]) == 2048

        q_vec = service.embed_query("Mobil EFT ücreti ne kadar?")
        assert len(q_vec) == 2048


def test_embed_query_empty_raises():
    service = EmbeddingService(model_name="./Bilge-embedding-1B", device="cpu", batch_size=1)
    with pytest.raises(ValueError):
        service.embed_query("   ")
