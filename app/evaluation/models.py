from decimal import Decimal
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BenchmarkSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    bank: str
    filename: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ExpectedFinancialRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: str
    bank: str
    category: str
    document_id: str
    page: int = Field(ge=1)
    description: str
    channel: Optional[str] = None
    transaction_type: Optional[str] = None
    fee: Optional[Decimal] = None
    currency: Optional[str] = None
    minimum_fee: Optional[Decimal] = None
    maximum_fee: Optional[Decimal] = None
    percentage_fee: Optional[Decimal] = None
    minimum_percentage_fee: Optional[Decimal] = None
    maximum_percentage_fee: Optional[Decimal] = None
    conditions: Optional[str] = None


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    query: str
    kind: Literal["single", "comparison", "unsupported"]
    category: Optional[str] = None
    expected_records: List[ExpectedFinancialRecord] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_expected_records(self) -> "BenchmarkCase":
        if self.kind == "unsupported" and self.expected_records:
            raise ValueError("Unsupported cases must not contain expected records.")
        if self.kind == "single" and len(self.expected_records) != 1:
            raise ValueError("Single-answer cases require exactly one expected record.")
        if self.kind == "comparison":
            banks = {record.bank.casefold() for record in self.expected_records}
            if len(self.expected_records) < 2 or len(banks) < 2:
                raise ValueError("Comparison cases require records from distinct banks.")
        if self.kind != "unsupported" and not self.category:
            raise ValueError("Answerable cases require an expected category.")
        return self


class BenchmarkDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=1)
    sources: List[BenchmarkSource]
    cases: List[BenchmarkCase]

    @model_validator(mode="after")
    def validate_dataset_references(self) -> "BenchmarkDataset":
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Benchmark case IDs must be unique.")

        source_ids = {source.document_id for source in self.sources}
        if len(source_ids) != len(self.sources):
            raise ValueError("Benchmark source document IDs must be unique.")

        missing_sources = {
            record.document_id
            for case in self.cases
            for record in case.expected_records
            if record.document_id not in source_ids
        }
        if missing_sources:
            raise ValueError(
                "Expected records reference unregistered benchmark sources: "
                + ", ".join(sorted(missing_sources))
            )
        return self


class RetrievedEvidence(BaseModel):
    rank: int
    record_id: str
    bank: Optional[str] = None
    document_id: Optional[str] = None
    page: Optional[int] = None
    description: Optional[str] = None


class EvaluationTargetResult(BaseModel):
    case_id: str
    query: str
    expected_record: Optional[ExpectedFinancialRecord] = None
    retrieved: List[RetrievedEvidence] = Field(default_factory=list)
    latency_ms: float = Field(ge=0)
    hit_at_5: Optional[bool] = None
    reciprocal_rank: Optional[float] = None
    citation_correct: Optional[bool] = None
    structured_record_correct: Optional[bool] = None
    abstained: Optional[bool] = None
    abstention_correct: Optional[bool] = None
    answer_status: Optional[Literal["answered", "not_found", "needs_clarification"]] = None


class EvaluationMetrics(BaseModel):
    case_count: int
    answerable_case_count: int
    unsupported_case_count: int
    expected_record_count: int
    hit_at_5: float
    mean_reciprocal_rank: float
    citation_accuracy: float
    structured_record_accuracy: float
    retrieval_latency_ms: float
    abstention_accuracy: Optional[float] = None
    answered_rate: Optional[float] = None
    not_found_rate: Optional[float] = None
    needs_clarification_rate: Optional[float] = None
    answerable_clarification_count: int = 0


class EvaluationReport(BaseModel):
    experiment: str
    dataset_version: int
    commit_hash: Optional[str] = None
    metrics: EvaluationMetrics
    results: List[EvaluationTargetResult]
    failures: List[EvaluationTargetResult]
