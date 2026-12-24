import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.api.schemas import (
    AskRequest,
    AskResponse,
    APIErrorResponse,
    BanksResponse,
    CompareRequest,
    CompareResponse,
    DocumentsResponse,
    DocumentSummary,
    HealthResponse,
    IngestMetadata,
    IngestResponse,
    SearchRecordResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    SUPPORTED_BANKS,
)
from app.core.config import settings
from app.ingestion.normalizer import normalize_channel
from app.services.answer_service import AnswerSource
from app.services.evidence import record_from_search_result
from app.services.tariff_matching import (
    amount_is_in_tier,
    extract_query_amount,
    extract_tier_band,
)

logger = logging.getLogger(__name__)
router = APIRouter(
    responses={
        422: {"model": APIErrorResponse, "description": "Request validation failed."},
        500: {"model": APIErrorResponse, "description": "Unexpected server error."},
    }
)


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Return service health and configuration status."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )


@router.post("/search", response_model=SearchResponse, tags=["Search"])
async def search(request: Request, payload: SearchRequest) -> SearchResponse:
    started_at = time.perf_counter()
    retriever = request.app.state.hybrid_retriever
    requested_amount = extract_query_amount(payload.query)
    requested_channel = payload.channel or normalize_channel(payload.query)
    results = await run_in_threadpool(
        retriever.search,
        payload.query,
        50 if requested_amount is not None else payload.limit,
        bank=payload.bank,
        category=payload.category,
        channel=requested_channel,
        effective_date=payload.effective_date,
        document_id=payload.document_id,
    )

    if requested_channel is not None:
        results = [
            result
            for result in results
            if record_from_search_result(result).channel == requested_channel
        ]
    if requested_amount is not None:
        tiered_results = []
        for result in results:
            record = record_from_search_result(result)
            tier = extract_tier_band(record.description)
            if tier is not None:
                tiered_results.append(
                    (result, amount_is_in_tier(requested_amount, tier))
                )
        if tiered_results:
            results = [
                result for result, matches in tiered_results if matches
            ]
    results = results[: payload.limit]

    items: List[SearchResultItem] = []
    for rank, result in enumerate(results, start=1):
        record = record_from_search_result(result)
        source = AnswerSource(
            document_id=record.document_id,
            filename=record.filename,
            page=record.page,
            section_path=record.section_path,
            effective_date=record.effective_date,
            source_updated_date=record.source_updated_date,
        )
        items.append(
            SearchResultItem(
                rank=rank,
                record_id=result.record_id,
                score=result.score,
                reranker_score=result.reranker_score,
                record=SearchRecordResponse(
                    **record.model_dump(
                        exclude={
                            "document_id",
                            "filename",
                            "page",
                            "publication_date",
                            "effective_date",
                            "source_updated_date",
                            "record_type",
                            "raw_text",
                        }
                    ),
                    source=source,
                ),
            )
        )

    duration_ms = (time.perf_counter() - started_at) * 1000
    logger.info(
        "search_completed result_count=%d duration_ms=%.2f",
        len(items),
        duration_ms,
    )
    return SearchResponse(
        query=payload.query,
        results=items,
        duration_ms=duration_ms,
    )


@router.post("/ask", response_model=AskResponse, tags=["Answers"])
async def ask(request: Request, payload: AskRequest) -> AskResponse:
    started_at = time.perf_counter()
    answer_service = request.app.state.answer_service
    answer = await run_in_threadpool(
        answer_service.answer,
        payload.query,
        bank=payload.bank,
        category=payload.category,
        channel=payload.channel,
        currency=payload.currency,
        effective_date=payload.effective_date,
        document_id=payload.document_id,
    )
    duration_ms = (time.perf_counter() - started_at) * 1000
    logger.info("ask_completed status=%s duration_ms=%.2f", answer.status, duration_ms)
    return AskResponse(**answer.model_dump(), duration_ms=duration_ms)


@router.post("/compare", response_model=CompareResponse, tags=["Comparison"])
async def compare(request: Request, payload: CompareRequest) -> CompareResponse:
    started_at = time.perf_counter()
    comparison_service = request.app.state.comparison_service
    comparison = await run_in_threadpool(
        comparison_service.compare,
        payload.query,
        payload.banks,
        category=payload.category,
        channel=payload.channel,
        transaction_type=payload.transaction_type,
        currency=payload.currency,
        effective_date=payload.effective_date,
    )
    duration_ms = (time.perf_counter() - started_at) * 1000
    logger.info(
        "compare_completed status=%s bank_count=%d duration_ms=%.2f",
        comparison.status,
        len(payload.banks),
        duration_ms,
    )
    return CompareResponse(**comparison.model_dump(), duration_ms=duration_ms)


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=201,
    responses={
        413: {"model": APIErrorResponse, "description": "Upload exceeds the configured limit."},
        415: {"model": APIErrorResponse, "description": "Upload is not a PDF."},
    },
    tags=["Documents"],
)
async def ingest(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    bank_name: str = Form(...),
    document_version: str = Form(default="v1"),
    publication_date: str = Form(default=""),
    effective_date: str = Form(default=""),
    source_url: str = Form(default=""),
) -> IngestResponse:
    started_at = time.perf_counter()
    try:
        metadata = IngestMetadata(
            bank_name=bank_name,
            document_version=document_version,
            publication_date=publication_date or None,
            effective_date=effective_date or None,
            source_url=source_url or None,
        )
    except ValidationError as exc:
        errors = [
            {key: value for key, value in error.items() if key not in {"input", "ctx"}}
            for error in exc.errors()
        ]
        raise HTTPException(status_code=422, detail=errors) from exc

    original_filename = file.filename or ""
    basename = original_filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not basename or Path(basename).suffix.casefold() != ".pdf":
        raise HTTPException(status_code=415, detail="Only PDF files are accepted.")

    safe_basename = re.sub(r"[^A-Za-z0-9._-]", "_", basename)[:100]
    if not safe_basename or safe_basename in {".", ".."}:
        safe_basename = "upload.pdf"

    content = await file.read(settings.max_upload_size_mb * 1024 * 1024 + 1)
    if len(content) > settings.max_upload_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"PDF exceeds the {settings.max_upload_size_mb} MB upload limit.",
        )
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=415, detail="Uploaded file is not a valid PDF.")

    manager = request.app.state.document_manager
    destination = manager.raw_dir / f"{uuid4().hex}_{safe_basename}"
    keep_uploaded_file = False
    try:
        await run_in_threadpool(destination.write_bytes, content)
        result: Dict[str, Any] = await run_in_threadpool(
            manager.ingest_pdf,
            destination,
            metadata.bank_name,
            metadata.document_version,
            metadata.publication_date,
            metadata.effective_date,
            str(metadata.source_url) if metadata.source_url else None,
        )
        keep_uploaded_file = result["status"] != "duplicate"
    finally:
        await file.close()
        if not keep_uploaded_file and destination.exists():
            await run_in_threadpool(destination.unlink)

    response.status_code = 200 if result["status"] == "duplicate" else 201
    duration_ms = (time.perf_counter() - started_at) * 1000
    logger.info(
        "document_ingest_completed status=%s document_id=%s record_count=%d duration_ms=%.2f",
        result["status"],
        result["document_id"],
        result["record_count"],
        duration_ms,
    )
    return IngestResponse(**result, duration_ms=duration_ms)


@router.get("/banks", response_model=BanksResponse, tags=["Documents"])
async def list_banks() -> BanksResponse:
    return BanksResponse(banks=list(SUPPORTED_BANKS))


@router.get("/documents", response_model=DocumentsResponse, tags=["Documents"])
async def list_documents(request: Request) -> DocumentsResponse:
    manager = request.app.state.document_manager
    entries = await run_in_threadpool(manager.load_registry)
    documents = [
        DocumentSummary(
            document_id=entry["document_id"],
            bank_name=entry["bank_name"],
            filename=entry["filename"],
            document_version=entry.get("document_version") or "v1",
            publication_date=entry.get("publication_date"),
            effective_date=entry.get("effective_date"),
            record_count=entry.get("record_count"),
        )
        for entry in entries
    ]
    return DocumentsResponse(documents=documents)


@router.delete(
    "/documents/{document_id}",
    status_code=204,
    response_class=Response,
    responses={404: {"model": APIErrorResponse, "description": "Document was not found."}},
    tags=["Documents"],
)
async def delete_document(request: Request, document_id: str) -> Response:
    manager = request.app.state.document_manager
    deleted = await run_in_threadpool(manager.delete_document, document_id, True)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document was not found.")
    logger.info("document_deleted document_id=%s", document_id)
    return Response(status_code=204)
