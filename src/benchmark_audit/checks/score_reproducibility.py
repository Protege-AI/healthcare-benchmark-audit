"""E1. Compare official run scores only under verified matching conditions."""

from copy import deepcopy
from dataclasses import dataclass
from math import atan, cos, isclose, isfinite, pi, sin, sqrt
from statistics import mean, stdev
from typing import Mapping, Optional, Sequence, Union


NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class E1Config:
    """One published, planned or observed configuration. None means unknown."""

    model: Optional[str] = None
    model_revision: Optional[str] = None
    reasoning_effort: Optional[str] = None
    temperature: Optional[Union[float, str]] = None
    split: Optional[str] = None
    grader: Optional[str] = None
    grader_settings: Optional[Mapping] = None
    seed: Optional[int] = None


@dataclass(frozen=True)
class E1Run:
    """One full evaluation, including the actual settings reported by the adapter."""

    score: Optional[float]
    config: E1Config
    complete: bool
    official_bootstrap_se: Optional[float] = None
    response_position_means: Optional[Sequence[float]] = None


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _known(value):
    return isinstance(value, str) and value.strip().lower() not in {
        "", "unknown", "unspecified", "undisclosed", "not reported", "default",
        "latest", "alias", "n/a", "not applicable", "unverified", "unreported", NOT_APPLICABLE,
    }


def _settings_known(settings):
    return isinstance(settings, Mapping) and all(
        _known(key) and (_known(value) or value == NOT_APPLICABLE
                         or _number(value) or isinstance(value, bool))
        for key, value in settings.items()
    )


def _differences(reference, candidate):
    """Require explicit values on both sides, including inapplicable controls."""
    if not isinstance(reference, E1Config) or not isinstance(candidate, E1Config):
        return {"configuration": "Missing published or replication settings"}
    checks = {
        "model": _known, "model_revision": _known, "split": _known, "grader": _known,
        "reasoning_effort": lambda x: x == NOT_APPLICABLE or _known(x),
        "temperature": lambda x: x == NOT_APPLICABLE or (_number(x) and x >= 0),
        "grader_settings": _settings_known,
    }
    if reference.seed is not None:
        checks["seed"] = lambda x: type(x) is int
    problems = {}
    for field, valid in checks.items():
        expected, observed = getattr(reference, field), getattr(candidate, field)
        if not valid(expected):
            problems[field] = "Unverified in the paper or released code"
        elif not valid(observed):
            problems[field] = "Unverified in the replication"
        elif expected != observed:
            problems[field] = "Mismatch"
        elif field == "grader_settings" and any(
            isinstance(expected[k], bool) != isinstance(observed[k], bool) for k in expected
        ):
            problems[field] = "Mismatch"
    if reference.model and reference.model_revision == reference.model:
        problems["model_revision"] = "Provide a revision distinct from the model name"
    return problems


def _t_integral(theta, df):
    # Substituting t = sqrt(df) tan(theta) makes the central probability a
    # ratio of integrals of cos(theta)**(df-1). Reduce powers by parts.
    c, s = cos(theta), sin(theta)
    value = theta if df % 2 else s
    for power in range(2 if df % 2 else 3, df, 2):
        value = (s * c ** (power - 1) + (power - 1) * value) / power
    return value


def _t_critical(df):
    """Two-sided 95% Student t critical value for integer degrees of freedom."""
    target = 0.95 * _t_integral(pi / 2, df)
    low, high = 0.0, 13.0  # df=1 gives the largest critical value (12.7062).
    for _ in range(55):
        mid = (low + high) / 2
        if _t_integral(atan(mid / sqrt(df)), df) < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def score_reproducibility(*, published_score, published: E1Config, runs=None,
                          planned: Optional[E1Config] = None, run=None, repeats=1) -> dict:
    """Audit saved E1Run objects or call run(planned) once per full replicate.

    For live evaluation the plan must match before the first call. Check the
    configuration actually used after each run, stopping on the first issue.
    Use a prediction interval for independent repeated runs. With one run,
    use a confidence interval only if the run supplies uncertainty evidence.
    """
    if (runs is None) == (run is None):
        raise ValueError("Provide either saved runs or a run callback")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if runs is not None and (planned is not None or repeats != 1):
        raise ValueError("planned and repeats apply only to live evaluation")
    if run is not None and not callable(run):
        raise TypeError("run must be a callable accepting the planned configuration")

    result = dict(check="E1", verdict="Undetermined", published_score=published_score,
                  runs_checked=0)
    if published_score is None:
        return dict(result, reason="No comparable published score")
    if not _number(published_score):
        raise ValueError("Expected a finite numeric published score")
    if run is not None:
        if planned is None:
            return dict(result, reason="Missing planned configuration")
        problems = _differences(published, planned)
        if problems:
            return dict(result, reason="Unverified planned configuration", issues=problems)
        runs = (run(deepcopy(planned)) for _ in range(repeats))

    scores = []
    for replicate in runs:
        if not isinstance(replicate, E1Run):
            raise TypeError("Every replicate must be an E1Run with observed settings")
        result["runs_checked"] += 1
        problems = _differences(published, replicate.config)
        if problems:
            return dict(result, reason="Unverified run configuration", issues=problems)
        if replicate.complete is not True or replicate.score is None:
            return dict(result, reason="Incomplete evaluation of the specified split")
        if not _number(replicate.score):
            raise ValueError("Expected a finite numeric run score")
        scores.append(replicate.score)

    if not scores:
        return dict(result, reason="No replicate scores")
    center = mean(scores)
    result.update(mean_score=center, difference=center - published_score, replicate_scores=scores)
    if len(scores) == 1:
        se = replicate.official_bootstrap_se
        positions = replicate.response_position_means
        if se is not None and positions is not None:
            raise ValueError("Choose one source of single-run uncertainty")
        if se is not None:
            if not _number(se) or se < 0:
                raise ValueError("Expected a finite nonnegative bootstrap standard error")
            margin = 1.96 * se
            result.update(interval_method="official_bootstrap_se", official_bootstrap_se=se)
        elif positions is not None:
            if (len(positions) < 2 or not all(_number(x) for x in positions)
                    or not isclose(mean(positions), center, abs_tol=1e-12)):
                raise ValueError("Expected at least two response-position means averaging to the run score")
            margin = _t_critical(len(positions) - 1) * stdev(positions) / sqrt(len(positions))
            result.update(interval_method="response_position_t", position_count=len(positions))
        else:
            return dict(result, reason="Missing uncertainty evidence for the single run")
        lower, upper = center - margin, center + margin
        return dict(result, confidence_interval_95=[lower, upper], verdict_basis="confidence_interval_95",
                    verdict="Pass" if lower <= published_score <= upper else "Fail")

    n = len(scores)
    df = n - 1
    sd = stdev(scores)
    critical = _t_critical(df)
    ci_margin = critical * sd / sqrt(n)
    se_pred = sd * sqrt(1 + 1 / n)
    margin = critical * se_pred
    lower, upper = center - margin, center + margin
    stat = p_value = None
    if se_pred:
        stat = (center - published_score) / se_pred
        central = _t_integral(atan(abs(stat) / sqrt(df)), df) / _t_integral(pi / 2, df)
        p_value = max(0.0, 1 - central)
    return dict(result, interval_method="student_t", verdict_basis="prediction_interval_95",
                sample_sd=sd, df=df, t_crit=critical, se_pred=se_pred, t_stat=stat, p_value=p_value,
                confidence_interval_95=[center - ci_margin, center + ci_margin],
                prediction_interval_95=[lower, upper],
                verdict="Pass" if lower <= published_score <= upper else "Fail")
