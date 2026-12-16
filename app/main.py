from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import router
from app.core.config import settings
from app.core.logging import setup_logging
from app.ingestion.document_manager import DocumentManager
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.vector_store import ChromaVectorStore
from app.services.answer_service import DeterministicAnswerService
from app.services.comparison_service import FeeComparisonService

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
        on_rebuild_bm25=retriever.rebuild_bm25,
    )
    reprocessed_count = document_manager.reprocess_missing_documents()
    loaded_count = retriever.load_processed_directory(settings.data_processed_dir)
    app.state.hybrid_retriever = retriever
    app.state.answer_service = DeterministicAnswerService(retriever)
    app.state.comparison_service = FeeComparisonService(retriever)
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


@app.exception_handler(StarletteHTTPException)
async def handle_http_exception(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    if isinstance(exc.detail, str):
        message = exc.detail
        details = None
    else:
        message = "Request could not be processed."
        details = exc.detail
    logger.warning(
        "http_error status_code=%d path=%s",
        exc.status_code,
        request.url.path,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "http_error",
            "message": message,
            "details": details,
        },
        headers=exc.headers,
    )


@app.exception_handler(Exception)
async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "unhandled_api_error path=%s error_type=%s",
        request.url.path,
        type(exc).__name__,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": "An unexpected error occurred.",
        },
    )


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    errors = [
        {key: value for key, value in error.items() if key not in {"input", "ctx"}}
        for error in exc.errors()
    ]
    logger.info(
        "request_validation_failed path=%s error_count=%d",
        request.url.path,
        len(errors),
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": "Request validation failed.",
            "details": errors,
        },
    )
