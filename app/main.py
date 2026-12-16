from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI

from app.api.routes import router
from app.core.config import settings
from app.core.logging import setup_logging
from app.ingestion.document_manager import DocumentManager
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.vector_store import ChromaVectorStore

setup_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ensure required data/database directories exist on startup."""
    settings.data_raw_dir.mkdir(parents=True, exist_ok=True)
    settings.data_processed_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_db_dir.mkdir(parents=True, exist_ok=True)

    retriever = HybridRetriever(ChromaVectorStore(), BM25Index())
    document_manager = DocumentManager(
        on_index_records=retriever.index_records,
        on_delete_vectors=retriever.delete_document,
    )
    reprocessed_count = document_manager.reprocess_missing_documents()
    loaded_count = retriever.load_processed_directory(settings.data_processed_dir)
    app.state.hybrid_retriever = retriever
    app.state.document_manager = document_manager

    logger.info("Starting %s v%s (%s)", settings.app_name, settings.app_version, settings.app_env)
    logger.info(
        "Reprocessed %d registered PDFs and loaded %d records into retrieval indexes.",
        reprocessed_count,
        loaded_count,
    )
    yield
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Yerel, LLM-bağımsız Türkçe bankacılık ücret ve komisyon bilgi sistemi.",
    lifespan=lifespan,
)
app.include_router(router)
