import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Sequence

from app.evaluation.loader import load_dataset
from app.evaluation.models import (
    BenchmarkCase,
    BenchmarkDataset,
    BenchmarkSource,
    ExpectedFinancialRecord,
)
from app.evaluation.runner import evaluate, export_report
from app.ingestion.schemas import FinancialRecord
from app.retrieval.hybrid_retriever import HybridSearchResult
from app.retrieval.record_utils import record_metadata, record_text


class StaticRetriever:
    def __init__(self, results: Sequence[HybridSearchResult]) -> None:
        self.results = list(results)
        self.calls = []

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        bank: Optional[str] = None,
        category: Optional[str] = None,
        channel: Optional[str] = None,
    ) -> Sequence[HybridSearchResult]:
        self.calls.append(
            {
                "query": query,
                "bank": bank,
                "category": category,
                "channel": channel,
            }
        )
        matches = [
            result
            for result in self.results
            if (bank is None or result.metadata["bank"] == bank)
            and (category is None or result.metadata["category"] == category)
        ]
        return matches[:limit]


def as_result(record: FinancialRecord) -> HybridSearchResult:
    return HybridSearchResult(
        record_id=f"{record.document_id}_{record.page}",
        text=record_text(record),
        metadata=record_metadata(record),
        score=1.0,
    )


def make_dataset() -> BenchmarkDataset:
    expected = ExpectedFinancialRecord(
        record_id="akbank_v1_1",
        bank="Akbank",
        category="EFT",
        document_id="akbank_v1",
        page=1,
        description="Mobil EFT ücreti",
        fee=Decimal("7.97"),
        currency="TRY",
    )
    return BenchmarkDataset(
        version=1,
        sources=[
            BenchmarkSource(
                document_id="akbank_v1",
                bank="Akbank",
                filename="akbank.pdf",
                sha256="a" * 64,
            )
        ],
        cases=[
            BenchmarkCase(
                case_id="answerable",
                query="Akbank mobil EFT ücreti",
                kind="single",
                category="EFT",
                expected_records=[expected],
            ),
            BenchmarkCase(
                case_id="unsupported",
                query="Bitcoin işlem komisyonu",
                kind="unsupported",
            ),
        ],
    )


def make_record(
    bank: str,
    document_id: str,
    description: str,
    fee: Decimal,
    page: int,
) -> FinancialRecord:
    return FinancialRecord(
        bank=bank,
        category="EFT",
        description=description,
        fee=fee,
        currency="TRY",
        document_id=document_id,
        filename=f"{bank.lower()}.pdf",
        page=page,
        raw_text=description,
    )


def test_evaluate_calculates_rank_citation_structure_and_abstention_metrics():
    gold = make_record("Akbank", "akbank_v1", "Mobil EFT ücreti", Decimal("7.97"), 1)
    distractor = make_record(
        "Akbank",
        "akbank_v1",
        "Başka EFT ücreti",
        Decimal("9.00"),
        2,
    )
    retriever = StaticRetriever([as_result(distractor), as_result(gold)])

    report = evaluate(
        make_dataset(),
        retriever,
        experiment="test",
        answerer=SimpleNamespace(
            answer=lambda _: SimpleNamespace(status="not_found")
        ),
    )

    assert report.metrics.case_count == 2
    assert report.metrics.expected_record_count == 1
    assert report.metrics.hit_at_5 == 1.0
    assert report.metrics.mean_reciprocal_rank == 0.5
    assert report.metrics.citation_accuracy == 0.0
    assert report.metrics.structured_record_accuracy == 0.0
    assert report.metrics.abstention_accuracy == 1.0
    assert report.results[1].abstention_correct is True
    assert len(report.failures) == 1
    assert retriever.calls[0]["query"] == "Akbank mobil EFT ücreti"
    assert retriever.calls[0]["category"] is None
    assert retriever.calls[0]["channel"] is None


def test_evaluation_does_not_filter_out_category_misclassified_gold_record():
    target = make_record(
        "Akbank",
        "akbank_v1",
        "Mobil EFT ücreti",
        Decimal("7.97"),
        1,
    ).model_copy(update={"category": "FAST"})
    retriever = StaticRetriever([as_result(target)])

    report = evaluate(make_dataset(), retriever, experiment="test")

    assert report.metrics.hit_at_5 == 1.0
    assert report.metrics.structured_record_accuracy == 0.0
    assert retriever.calls[0]["category"] is None


def test_evaluation_report_exports_json_and_csv(tmp_path: Path):
    record = make_record("Akbank", "akbank_v1", "Mobil EFT ücreti", Decimal("7.97"), 1)
    report = evaluate(
        make_dataset(),
        StaticRetriever([as_result(record)]),
        experiment="test",
    )

    json_path = tmp_path / "nested" / "report.json"
    csv_path = tmp_path / "report.csv"
    export_report(report, json_path)
    export_report(report, csv_path)

    exported_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert exported_json["metrics"]["hit_at_5"] == 1.0
    with csv_path.open(encoding="utf-8", newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    assert len(rows) == 2
    assert rows[0]["expected_record_id"] == "akbank_v1_1"


def test_curated_benchmark_has_expected_phase_11_distribution():
    benchmark_path = Path(__file__).parents[1] / "data" / "evaluation" / "benchmark.json"
    dataset = load_dataset(benchmark_path)

    assert len(dataset.cases) == 40
    assert sum(case.kind == "single" for case in dataset.cases) == 25
    assert sum(case.kind == "comparison" for case in dataset.cases) == 7
    assert sum(case.kind == "unsupported" for case in dataset.cases) == 8
    assert Counter(
        case.category for case in dataset.cases if case.kind == "single"
    ) == {
        "EFT": 6,
        "FAST": 2,
        "Havale": 2,
        "Credit Card": 8,
        "Other Banking Fees": 7,
    }
    assert sum(len(case.expected_records) for case in dataset.cases) == 39
