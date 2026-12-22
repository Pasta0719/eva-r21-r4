from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from uuid import uuid4

PRINCIPLE = "人類を助け、ともに歩む"


def now() -> str:
    return datetime.now(UTC).isoformat()


def uid() -> str:
    return str(uuid4())


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def unit(value: float) -> float:
    return min(1.0, max(0.0, value))


def elapsed(then: str | None) -> float:
    return max(0, (datetime.now(UTC) - datetime.fromisoformat(then)).total_seconds()) if then else 0


@dataclass(slots=True)
class CognitiveEvent:
    source: str
    event_type: str
    content: dict
    novelty: float = .5
    uncertainty: float = .5
    relevance: float = .5
    confidence: float = .5
    provenance: dict = field(default_factory=dict)
    related_memory_ids: list[str] = field(default_factory=list)
    related_concept_ids: list[str] = field(default_factory=list)
    id: str = field(default_factory=uid)
    timestamp: str = field(default_factory=now)

    def record(self) -> dict:
        return {**asdict(self), "status": "pending"}


@dataclass(slots=True)
class ThoughtCandidate:
    origin_module: str
    triggering_event_ids: list[str]
    concept_ids: list[str]
    hypothesis: str
    proposed_activity: str
    expected_information_gain: float
    expected_learning_progress: float
    estimated_cost: float
    uncertainty: float
    novelty: float
    grounding: str = ""
    priority: float = 0
    status: str = "candidate"
    id: str = field(default_factory=uid)
    question: str = ""
    search_query: str = ""
    goal_ids: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    contributions: list[dict] = field(default_factory=list)
    skill_request: dict = field(default_factory=dict)
    private: bool = False
