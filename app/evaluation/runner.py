import csv
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, List, Mapping, Optional, Protocol, Sequence

from app.evaluation.models import (
    BenchmarkDataset,
    EvaluationMetrics,
    EvaluationReport,
    EvaluationTargetResult,
    ExpectedFinancialRecord,
    RetrievedEvidence,
)
from app.ingestion.schemas import FinancialRecord


class SearchResult(Protocol):
    record_id: str
    text: str
    metadata: Mapping[str, Any]


class EvaluationRetriever(Protocol):
    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        bank: Optional[str] = None,
        category: Optional[str] = None,
        channel: Optional[str] = None,
    ) -> Sequence[SearchResult]:
        ...


class EvaluationAnswerer(Protocol):
    def answer(self, query: str) -> Any:
        ...


def _record_matches(
    expected: ExpectedFinancialRecord,
    result: SearchResult,
) -> bool:
    metadata = dict(result.metadata)
    metadata.update(
        {
            "description": metadata.get("description") or result.text,
            "raw_text": result.text,
        }
    )
    actual = FinancialRecord.model_validate(metadata)
    return all(
        getattr(actual, field_name) == getattr(expected, field_name)
        for field_name in expected.model_fields_set - {"record_id"}
    )


def _evidence(result: SearchResult, rank: int) -> RetrievedEvidence:
    metadata = result.metadata
    page = metadata.get("page")
    return RetrievedEvidence(
        rank=rank,
        record_id=result.record_id,
        bank=metadata.get("bank"),
        document_id=metadata.get("document_id"),
        page=int(page) if page is not None else None,
        description=metadata.get("description") or result.text,
    )


def _git_commit_hash() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def evaluate(
    dataset: BenchmarkDataset,
    retriever: EvaluationRetriever,
    *,
    experiment: str,
    answerer: Optional[EvaluationAnswerer] = None,
) -> EvaluationReport:
    """Measure ranked retrieval, citations, record fields, latency, and abstention."""
    if not experiment.strip():
        raise ValueError("Experiment name cannot be empty.")

    results: List[EvaluationTargetResult] = []
    latencies: List[float] = []
    expected_targets = 0
    hit_count = 0
    reciprocal_ranks: List[float] = []
    citation_count = 0
    structured_count = 0
    unsupported_count = 0
    correct_abstentions = 0
    status_counts = {"answered": 0, "not_found": 0, "needs_clarification": 0}
    answerable_clarification_count = 0

    for case in dataset.cases:
        if case.kind == "unsupported":
            started = time.perf_counter()
            retrieved = retriever.search(case.query, limit=5)
            latency_ms = (time.perf_counter() - started) * 1000
            latencies.append(latency_ms)
            abstained: Optional[bool] = None
            ans_status: Optional[str] = None
            if answerer is not None:
                ans_status = answerer.answer(case.query).status
                if ans_status in status_counts:
                    status_counts[ans_status] += 1
                abstained = ans_status != "answered"
                unsupported_count += 1
                correct_abstentions += int(abstained)
            results.append(
                EvaluationTargetResult(
                    case_id=case.case_id,
                    query=case.query,
                    retrieved=[
                        _evidence(candidate, rank)
                        for rank, candidate in enumerate(retrieved[:5], start=1)
                    ],
                    latency_ms=latency_ms,
                    abstained=abstained,
                    abstention_correct=abstained if answerer is not None else None,
                    answer_status=ans_status,
                )
            )
            continue

        for expected in case.expected_records:
            started = time.perf_counter()
            retrieved = retriever.search(
                case.query,
                limit=5,
                bank=expected.bank,
            )
            latency_ms = (time.perf_counter() - started) * 1000
            latencies.append(latency_ms)
            ranked = list(retrieved[:5])
            matching_ranks = [
                rank
                for rank, candidate in enumerate(ranked, start=1)
                if candidate.record_id == expected.record_id
            ]
            reciprocal_rank = 1 / matching_ranks[0] if matching_ranks else 0.0
            citation_correct = bool(ranked) and (
                ranked[0].metadata.get("document_id") == expected.document_id
                and ranked[0].metadata.get("page") == expected.page
            )
            structured_correct = bool(ranked) and _record_matches(
                expected,
                ranked[0],
            )
            target_status: Optional[str] = None
            if answerer is not None:
                target_status = answerer.answer(case.query).status
                if target_status in status_counts:
                    status_counts[target_status] += 1
                if target_status == "needs_clarification":
                    answerable_clarification_count += 1
                    structured_correct = False
            expected_targets += 1
            hit_count += int(bool(matching_ranks))
            reciprocal_ranks.append(reciprocal_rank)
            citation_count += int(citation_correct)
            structured_count += int(structured_correct)

            results.append(
                EvaluationTargetResult(
                    case_id=case.case_id,
                    query=case.query,
                    expected_record=expected,
                    retrieved=[
                        _evidence(candidate, rank)
                        for rank, candidate in enumerate(ranked, start=1)
                    ],
                    latency_ms=latency_ms,
                    hit_at_5=bool(matching_ranks),
                    reciprocal_rank=reciprocal_rank,
                    citation_correct=citation_correct,
                    structured_record_correct=structured_correct,
                    answer_status=target_status,
                )
            )

    if expected_targets == 0:
        raise ValueError("Benchmark must include at least one answerable expected record.")

    failures = [
        result
        for result in results
        if result.expected_record is not None
        and not (
            result.hit_at_5
            and result.citation_correct
            and result.structured_record_correct
        )
    ]
    total_status_checks = sum(status_counts.values())
    metrics = EvaluationMetrics(
        case_count=len(dataset.cases),
        answerable_case_count=sum(case.kind != "unsupported" for case in dataset.cases),
        unsupported_case_count=sum(case.kind == "unsupported" for case in dataset.cases),
        expected_record_count=expected_targets,
        hit_at_5=hit_count / expected_targets,
        mean_reciprocal_rank=statistics.fmean(reciprocal_ranks),
        citation_accuracy=citation_count / expected_targets,
        structured_record_accuracy=structured_count / expected_targets,
        retrieval_latency_ms=statistics.fmean(latencies),
        abstention_accuracy=(
            correct_abstentions / unsupported_count if unsupported_count else None
        ),
        answered_rate=(status_counts["answered"] / total_status_checks if total_status_checks else None),
        not_found_rate=(status_counts["not_found"] / total_status_checks if total_status_checks else None),
        needs_clarification_rate=(
            status_counts["needs_clarification"] / total_status_checks if total_status_checks else None
        ),
        answerable_clarification_count=answerable_clarification_count,
    )
    return EvaluationReport(
        experiment=experiment,
        dataset_version=dataset.version,
        commit_hash=_git_commit_hash(),
        metrics=metrics,
        results=results,
        failures=failures,
    )


def export_report(report: EvaluationReport, output_path: Path) -> None:
    """Export a complete JSON report or one CSV row per evaluated target."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.casefold()
    if suffix == ".json":
        output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return
    if suffix != ".csv":
        raise ValueError("Report output must use a .json or .csv extension.")

    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=(
                "experiment",
                "case_id",
                "query",
                "expected_record_id",
                "expected_bank",
                "expected_document_id",
                "expected_page",
                "hit_at_5",
                "reciprocal_rank",
                "citation_correct",
                "structured_record_correct",
                "latency_ms",
                "retrieved_record_ids",
                "abstention_correct",
            ),
        )
        writer.writeheader()
        for result in report.results:
            expected = result.expected_record
            writer.writerow(
                {
                    "experiment": report.experiment,
                    "case_id": result.case_id,
                    "query": result.query,
                    "expected_record_id": expected.record_id if expected else "",
                    "expected_bank": expected.bank if expected else "",
                    "expected_document_id": expected.document_id if expected else "",
                    "expected_page": expected.page if expected else "",
                    "hit_at_5": result.hit_at_5,
                    "reciprocal_rank": result.reciprocal_rank,
                    "citation_correct": result.citation_correct,
                    "structured_record_correct": result.structured_record_correct,
                    "latency_ms": result.latency_ms,
                    "retrieved_record_ids": "|".join(
                        evidence.record_id for evidence in result.retrieved
                    ),
                    "abstention_correct": result.abstention_correct,
                }
            )
