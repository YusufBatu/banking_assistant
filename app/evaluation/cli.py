import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List

from app.core.config import settings
from app.evaluation.loader import load_dataset
from app.evaluation.models import BenchmarkDataset
from app.evaluation.runner import evaluate, export_report
from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.normalizer import normalize_date, normalize_record
from app.ingestion.schemas import FinancialRecord
from app.ingestion.table_extractor import extract_tables_as_records
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.vector_store import ChromaVectorStore
from app.services.answer_service import DeterministicAnswerService


def _read_source_records(dataset: BenchmarkDataset) -> Dict[str, List[FinancialRecord]]:
    registry_path = settings.data_raw_dir / "document_registry.json"
    if not registry_path.exists():
        raise FileNotFoundError(f"Document registry not found: {registry_path}")
    registry_data = json.loads(registry_path.read_text(encoding="utf-8"))
    registry = {
        entry["document_id"]: entry
        for entry in registry_data
        if entry.get("document_id")
    }

    records_by_document: Dict[str, List[FinancialRecord]] = {}
    records_by_id: Dict[str, FinancialRecord] = {}
    for source in dataset.sources:
        entry = registry.get(source.document_id)
        if entry is None:
            raise ValueError(
                f"Benchmark source is not registered: {source.document_id}"
            )
        raw_path_value = entry.get("raw_path")
        raw_path = Path(raw_path_value) if raw_path_value else (
            settings.data_raw_dir
            / source.bank.lower().replace(" ", "_")
            / source.filename
        )
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Benchmark source PDF is missing: {raw_path}"
            )
        actual_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        if actual_hash != source.sha256:
            raise ValueError(
                f"Source PDF hash mismatch for '{source.filename}'; "
                "update the manually verified benchmark before evaluating."
            )

        extracted = extract_tables_as_records(
            pdf_path=raw_path,
            bank=source.bank,
            document_id=source.document_id,
            publication_date=normalize_date(entry.get("publication_date")),
            effective_date=normalize_date(entry.get("effective_date")),
        )
        records = [
            normalize_record(record, index)
            for index, record in enumerate(extracted)
        ]
        if not records:
            raise ValueError(f"No records were extracted from {source.filename}.")
        records_by_document[source.document_id] = records
        records_by_id.update(
            {
                f"{source.document_id}_{index}": record
                for index, record in enumerate(records)
            }
        )

    for case in dataset.cases:
        for expected in case.expected_records:
            extracted = records_by_id.get(expected.record_id)
            if extracted is None:
                raise ValueError(
                    f"Gold record '{expected.record_id}' is not present in the "
                    "verified source extraction."
                )
            if (
                extracted.document_id != expected.document_id
                or extracted.page != expected.page
                or extracted.description != expected.description
            ):
                raise ValueError(
                    f"Gold record '{expected.record_id}' no longer matches its "
                    "source location or description."
                )
    return records_by_document


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the manually verified bank-fee retrieval benchmark."
    )
    parser.add_argument(
        "--experiment",
        choices=("baseline-semantic", "bilge-semantic", "bilge-hybrid", "bilge-hybrid-v2"),
        required=True,
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/evaluation/benchmark.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-name",
        help="Embedding model for baseline-semantic; defaults to the configured Bilge model otherwise.",
    )
    args = parser.parse_args()
    if args.experiment == "baseline-semantic" and not args.model_name:
        parser.error("--model-name is required for baseline-semantic.")

    dataset = load_dataset(args.dataset)
    records_by_document = _read_source_records(dataset)
    model_name = args.model_name or settings.embedding_model_name
    embedding_service = EmbeddingService(
        model_name=model_name,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )

    with TemporaryDirectory(prefix="bank-fee-evaluation-") as temp_dir:
        vector_store = ChromaVectorStore(
            embedding_service=embedding_service,
            persist_directory=Path(temp_dir),
            collection_name="benchmark_records",
        )
        if args.experiment in ("bilge-hybrid", "bilge-hybrid-v2"):
            retriever = HybridRetriever(vector_store, BM25Index())
            index_records = retriever.index_records
        else:
            retriever = vector_store
            index_records = vector_store.index_records

        for records in records_by_document.values():
            index_records(records)

        report = evaluate(
            dataset,
            retriever,
            experiment=args.experiment,
            answerer=DeterministicAnswerService(retriever),
        )
        export_report(report, args.output)

    print(
        f"{report.experiment}: "
        f"Hit@5={report.metrics.hit_at_5:.3f}, "
        f"MRR={report.metrics.mean_reciprocal_rank:.3f}, "
        f"citation={report.metrics.citation_accuracy:.3f}, "
        f"record={report.metrics.structured_record_accuracy:.3f}, "
        f"latency_ms={report.metrics.retrieval_latency_ms:.2f}, "
        f"abstention={report.metrics.abstention_accuracy}, "
        f"failures={len(report.failures)}"
    )
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
