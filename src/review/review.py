"""Render a local review and match the exported decisions to its exact edits."""

from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path


class Review:
    def __init__(self, check: str, rows: list):
        self.check = check
        self.contextual = check in ("E6", "E7", "E8")
        self.rows = rows
        contents = json.dumps([check, rows], ensure_ascii=False, allow_nan=False)
        self.review_id = sha256(contents.encode()).hexdigest()

    def write_html(self, path: Path) -> Path:
        data = {"check": self.check, "review_id": self.review_id, "pairs": self.rows}
        # Escape the script terminator even when the source text contains HTML.
        payload = json.dumps(data, ensure_ascii=False).replace("<", r"\u003c")
        template = files(__package__).joinpath("review.html").read_text(encoding="utf-8")
        with path.open("x", encoding="utf-8") as f:
            f.write(template.replace("<!--PAYLOAD-->", payload))
        return path

    def approved(self, path: Path) -> dict:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or data.get("review_id") != self.review_id
                or data.get("check", self.check) != self.check):
            raise ValueError("Decisions do not match these prompts and edits")
        decisions = data.get("decisions")
        if not isinstance(decisions, list) or len(decisions) != len(self.rows):
            raise ValueError("A decision is required for every proposed edit")
        approved = {}
        for i, (row, decision) in enumerate(zip(self.rows, decisions)):
            if (not isinstance(decision, dict) or type(decision.get("case_id")) is not type(row["case_id"])
                    or decision.get("case_id") != row["case_id"]
                    or decision.get("status") not in ("approved", "excluded")):
                raise ValueError(f"Missing or mismatched decision for review item {i + 1}")
            if not self.contextual and ("correction" in decision or "approved_text" in decision):
                raise ValueError("This check requires the original automated transformation")
            if decision["status"] == "approved":
                text = decision.get("correction", row["edited"])
                if self.contextual and (not isinstance(text, str) or not text.strip()
                                        or text.strip() == row["original"].strip()
                                        or decision.get("approved_text") != text):
                    raise ValueError(f"Review item {i + 1} needs approval of the final text")
                approved[i] = text
        return approved
