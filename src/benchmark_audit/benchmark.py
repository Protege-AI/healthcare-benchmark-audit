"""Connect a benchmark's own data loader and grader to Benchmark Audit."""

from __future__ import annotations

from inspect import signature
from types import ModuleType
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence, Union

from .formats import Case, Grade


class Benchmark:
    """Adapt a benchmark's loader and official grader to shared case and grade formats."""

    def __init__(
        self,
        load_cases: Callable[[], Iterable[Union[Case, Mapping[str, Any]]]],
        grade: Callable[[Case, Any], Union[Grade, Mapping[str, Any], int, float, None]],
        get_response: Optional[Callable[[Case], Any]] = None,
        *,
        official_aggregate: Optional[Callable[[Sequence[Case], Sequence[Grade]], Optional[float]]] = None,
    ) -> None:
        # Validate the calling convention without loading data or invoking a grader.
        for name, function, args in (
            ("load_cases", load_cases, ()),
            ("grade", grade, ("case", "answer")),
            ("get_response", get_response, ("case",)),
            ("official_aggregate", official_aggregate, ("cases", "grades")),
        ):
            if name in ("get_response", "official_aggregate") and function is None:
                continue
            expected = f"{name}({', '.join(args)})"
            if not callable(function):
                raise TypeError(f"Expected a callable {expected}")
            try:
                signature(function).bind(*args)
            except TypeError as error:
                raise TypeError(f"Cannot call {expected}: {error}") from error
            except ValueError:
                # Some extension functions have no inspectable signature.
                continue
        self._load_cases = load_cases
        self._grade = grade
        self.get_response = get_response
        self.official_aggregate = official_aggregate

    def load_cases(self) -> Iterator[Case]:
        """Validate IDs within each traversal of the evaluation split."""
        seen = set()
        for item in self._load_cases():
            if isinstance(item, Mapping):
                item = Case(**item)
            if not isinstance(item, Case):
                raise TypeError("load_cases() must yield Case objects or mappings")
            if item.case_id in seen:
                raise ValueError(f"Duplicate case_id in evaluation split: {item.case_id!r}")
            seen.add(item.case_id)
            yield item

    def grade(self, case: Case, answer: Any) -> Optional[Grade]:
        """Pass answers through unchanged. None means the grader returned no score."""
        result = self._grade(case, answer)
        if result is None or isinstance(result, Grade):
            return result
        if isinstance(result, Mapping):
            return Grade(**result)
        return Grade(score=result)

    def response_for(self, case: Case) -> Any:
        """Prefer an attached reply, even an empty one, before consulting the adapter."""
        if case.response is not None or self.get_response is None:
            return case.response
        return self.get_response(case)

    @classmethod
    def from_module(cls, module: ModuleType) -> Benchmark:
        """Load a module's grader, case loader and optional benchmark functions."""
        return cls(
            load_cases=getattr(module, "load_cases", None),
            grade=getattr(module, "grade", None),
            get_response=getattr(module, "get_response", None),
            official_aggregate=getattr(module, "official_aggregate", None),
        )
