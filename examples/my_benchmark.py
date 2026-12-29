"""Copy this file and replace the synthetic examples with your own benchmark."""

from benchmark_audit import Case, Grade

SAVED_REPLIES = {"addition-1": "5", "addition-2": "6"}


def load_cases():
    """Return or yield the cases from your evaluation split."""
    return [
        Case(case_id="addition-1", prompt="What is 2 + 3?", reference_answer="5"),
        Case(case_id="addition-2", prompt="What is 3 + 4?", reference_answer="7"),
    ]


def grade(case, answer):
    """Call your benchmark's official grader with the supplied answer."""
    return Grade(score=int(answer == case.reference_answer), max_score=1)


def get_response(case):
    """Return a saved model reply. Omit this function if none are available."""
    return SAVED_REPLIES.get(case.case_id)
