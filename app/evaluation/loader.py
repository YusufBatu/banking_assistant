import json
from pathlib import Path
from typing import Any, Dict, List

from app.evaluation.models import (
    BenchmarkDataset,
    ExpectedFinancialRecord,
)


def load_dataset(path: Path) -> BenchmarkDataset:
    """Load a benchmark file and resolve case record IDs to gold records."""
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Benchmark file must contain a JSON object.")

    raw_records = data.pop("records", None)
    if not isinstance(raw_records, list):
        raise ValueError("Benchmark file must contain a records list.")

    records: Dict[str, ExpectedFinancialRecord] = {}
    for raw_record in raw_records:
        record = ExpectedFinancialRecord.model_validate(raw_record)
        if record.record_id in records:
            raise ValueError(f"Duplicate benchmark record ID: {record.record_id}")
        records[record.record_id] = record

    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("Benchmark file must contain a cases list.")

    resolved_cases: List[Dict[str, Any]] = []
    for raw_case in raw_cases:
        if not isinstance(raw_case, dict):
            raise ValueError("Every benchmark case must be a JSON object.")
        expected_ids = raw_case.get("expected_records", [])
        if not isinstance(expected_ids, list) or any(
            not isinstance(record_id, str) for record_id in expected_ids
        ):
            raise ValueError(
                f"Case '{raw_case.get('case_id', '<unknown>')}' must list record IDs."
            )
        try:
            expected_records = [records[record_id] for record_id in expected_ids]
        except KeyError as exc:
            raise ValueError(
                f"Case '{raw_case.get('case_id', '<unknown>')}' references "
                f"unknown record ID '{exc.args[0]}'."
            ) from exc
        resolved_cases.append(
            {**raw_case, "expected_records": expected_records}
        )

    return BenchmarkDataset.model_validate(
        {**data, "cases": resolved_cases}
    )
