from __future__ import annotations

from typing import Dict, Protocol, Sequence


class RerankableCandidate(Protocol):
    record_id: str
    text: str


class CandidateReranker(Protocol):
    """Optional scoring interface for a separately configured reranking model."""

    def score(
        self,
        query: str,
        candidates: Sequence[RerankableCandidate],
    ) -> Dict[str, float]:
        """Return one comparable score for every candidate record ID."""