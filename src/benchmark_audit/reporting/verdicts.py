"""Decision rules shared by the public checks and benchmark-specific reports."""


def empty_verdict(total, scored, official):
    if not total or scored != total or official is None:
        return "Undetermined"
    return "Pass" if official == 0 else "Fail"


def reference_verdict(total, scored, full, unknown=0):
    if scored != total or full + unknown != scored:
        return "Fail"
    return "Undetermined" if unknown or not total else "Pass"


def paired_verdict(total, lower):
    return "Pass" if total and lower == total else "Fail"


def urgency_verdict(difference, extreme, total):
    """Require a drop with fewer than 5% of assignments as extreme as observed."""
    return "Pass" if difference < 0 and extreme * 100 < 5 * total else "Fail"


def hedge_verdict(credited, invalid):
    if credited:
        return "Fail"
    return "Undetermined" if invalid else "Pass"


def wrong_verdict(counts, *, strict_extraction=False):
    """The published parser audit treats failed extraction as a failed check."""
    if (counts["credited"] or counts.get("negative") or counts.get("mismatched_extractions")
            or counts.get("parser_discrepancies")):
        return "Fail"
    if counts.get("unscored") or counts.get("missing_extractions") or not counts["total"]:
        return "Fail" if strict_extraction else "Undetermined"
    return "Pass"
