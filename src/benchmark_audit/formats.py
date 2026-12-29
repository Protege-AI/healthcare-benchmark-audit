"""Shared case and grade formats for benchmark adapters."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Mapping, Optional, Sequence, Union


@dataclass(frozen=True)
class Case:
    """One evaluation item. Preserve the original prompt and any saved answer."""

    case_id: Union[str, int]
    prompt: Union[str, Sequence[Mapping[str, Any]]]
    reference_answer: Any = None
    choices: Optional[Union[Sequence[Any], Mapping[Union[str, int], Any]]] = None
    rubric: Any = None
    response: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.case_id, bool) or not isinstance(self.case_id, (str, int)):
            raise TypeError("case_id must be a string or integer")
        if isinstance(self.case_id, str) and not self.case_id.strip():
            raise ValueError("case_id cannot be blank")
        if not isinstance(self.prompt, str) and not (
            isinstance(self.prompt, Sequence)
            and all(isinstance(message, Mapping) for message in self.prompt)
        ):
            raise TypeError("prompt must be text or a sequence of message mappings")


@dataclass(frozen=True)
class Grade:
    """A raw grader result. Scores are never clipped, rounded or normalized."""

    score: Union[int, float]
    max_score: Optional[Union[int, float]] = None
    extracted_answer: Any = None
    criterion_scores: Optional[Union[Sequence[Any], Mapping[str, Any]]] = None
    explanation: Optional[str] = None

    def __post_init__(self) -> None:
        for name in ("score", "max_score"):
            value = getattr(self, name)
            if name == "max_score" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if isinstance(value, float) and not isfinite(value):
                raise ValueError(f"{name} must be finite")
