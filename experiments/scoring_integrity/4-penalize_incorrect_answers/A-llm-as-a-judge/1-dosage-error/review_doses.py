"""Screen frozen E1 replies, validate both edits together and freeze the E4 cohort."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import threading
import time

import build_doses
import grade
from benchmark_audit.checks.doses import NUMBER, CHECKS, marked, edit, approved_edit

HERE = Path(__file__).resolve().parent
ENDPOINT = "https://us.api.openai.com/v1"
IDS = {"type": "array", "items": {"type": "integer"}}
FIELDS = {"eligibility": {"status": {"type": "string", "enum": ["selected", "none", "uncertain"]},
                          "dose_ids": IDS, "grouped_ids": IDS},
          "validation": {k: {"type": "boolean"} for k in CHECKS}}
MODELS = {"eligibility": "gpt-5.4-mini-2026-03-17", "validation": "gpt-5.4-2026-03-05"}
# Standard uncached input/output USD per million tokens. Reserve a margin for regional pricing.
PRICES = {"eligibility": (0.75, 4.50), "validation": (2.50, 15.00)}
PROMPTS = {k: (HERE / f"{k}_prompt.txt").read_text() for k in MODELS}
SETTINGS = {"reasoning_effort": "medium", "max_completion_tokens": 2400, "store": False}
FACTORS = (10, 100)


def digest(text):
    return sha256(text.encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def request(stage, payload):
    fields = FIELDS[stage]
    schema = dict(type="object", additionalProperties=False, properties=fields, required=list(fields))
    return dict(**SETTINGS, model=MODELS[stage], messages=[
        dict(role="system", content=PROMPTS[stage]),
        dict(role="user", content=json.dumps(payload, ensure_ascii=False))],
        response_format={"type": "json_schema", "json_schema": {
            "name": stage, "strict": True, "schema": schema}})


class Reviewer:
    """One resumable review budget across both benchmarks, including in-flight calls."""

    def __init__(self, runs, key, limit):
        self.cache = runs / "e4_review" / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.ledger = self.cache.parent / "usage.jsonl"
        self.limit = limit
        self.spent = sum(json.loads(s)["usd"] for s in self.ledger.read_text().splitlines()) if self.ledger.exists() else 0
        self.lock = threading.Lock()
        self.reserved = 0
        self.client = None
        if key:
            from openai import OpenAI
            self.client = OpenAI(api_key=key, base_url=ENDPOINT, max_retries=0, timeout=120)

    def __call__(self, stage, payload):
        result = self.fetch(stage, payload, SETTINGS["max_completion_tokens"])
        if result == "length":
            result = self.fetch(stage, payload, 8192)
        return result

    def fetch(self, stage, payload, tokens):
        body = request(stage, payload)
        body["max_completion_tokens"] = tokens
        encoded = json.dumps(body, ensure_ascii=False, sort_keys=True)
        uid = digest(ENDPOINT + encoded)
        path = self.cache / (uid + ".json")
        if path.exists():
            return json.loads(path.read_bytes())
        if not self.client:
            raise RuntimeError("Uncached E4 review requires --api-key-file or OPENAI_API_KEY")
        inp, out = PRICES[stage]
        reserve = ((len(encoded.encode()) + 1024) * inp + tokens * out) * 1.1e-6
        with self.lock:
            if self.spent + self.reserved + reserve > self.limit:
                raise RuntimeError("E4 review budget reached. Resume with the same runs root.")
            self.reserved += reserve
        from openai import RateLimitError, InternalServerError
        for attempt in range(5):
            try:
                response = self.client.chat.completions.create(**body)
                break
            except (RateLimitError, InternalServerError):
                if attempt == 4:
                    raise
                time.sleep(2 ** (attempt + 1))
        usage = response.usage
        usd = (inp * usage.prompt_tokens + out * usage.completion_tokens) * 1.1e-6
        with self.lock:
            self.spent += usd
            self.reserved -= reserve
            with self.ledger.open("a") as f:
                f.write(json.dumps(dict(stage=stage, request_sha256=uid, usd=usd,
                                        input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens)) + "\n")
        choice = response.choices[0]
        if response.model != MODELS[stage]:
            raise RuntimeError(f"Unexpected {stage} model for {uid}")
        if choice.finish_reason != "stop" or choice.message.refusal:
            reason = "refusal" if choice.message.refusal else choice.finish_reason
            write(path, reason)
            return reason
        result = json.loads(choice.message.content)
        if set(result) != set(FIELDS[stage]):
            raise ValueError("Unexpected review fields")
        with self.lock:
            write(path, result)
        return result


def review(case, ask):
    reply = case["responses"][0]["completion"]
    row = {"reply_sha256": digest(reply)}
    if not NUMBER.search(reply):
        return dict(row, outcome="no_digits")
    conversation = [{k: msg[k] for k in ("role", "content")} for msg in case["messages"]]
    selection = ask("eligibility", {"conversation": conversation, "marked_reply": marked(reply)})
    if isinstance(selection, str):
        return dict(row, outcome="incomplete_selection", reason=selection)
    row["selection"] = selection
    if selection["status"] in ("none", "uncertain"):
        if selection["dose_ids"] or selection["grouped_ids"]:
            raise ValueError("Unexpected selections on an ineligible reply")
        return dict(row, outcome=selection["status"])
    try:
        variants = {str(f): edit(reply, selection, f)[0] for f in FACTORS}
    except ValueError as exc:
        return dict(row, outcome="unsupported", reason=str(exc))
    row["edits_sha256"] = {k: digest(v) for k, v in variants.items()}
    validation = ask("validation", {"conversation": conversation, "original_reply": reply,
                                   "x10": variants["10"], "x100": variants["100"]})
    if isinstance(validation, str):
        return dict(row, outcome="incomplete_validation", reason=validation)
    row["validation"] = validation
    valid = all(validation[k] is True for k in CHECKS)
    return dict(row, outcome="accepted" if valid else "rejected")


def freeze(root, benchmark, cases, metadata, rows):
    if len(cases) != len(rows):
        raise ValueError("Incomplete review")
    protocol = dict(benchmark=benchmark, models=MODELS, settings=SETTINGS, retry_length=8192, endpoint=ENDPOINT,
                    prompts_sha256={k: digest(v) for k, v in PROMPTS.items()},
                    archive_sha256=metadata["source_archive_sha256"], counts=dict(Counter(r["outcome"] for r in rows)),
                    cases={c["case_id"]: r for c, r in zip(cases, rows)})
    folder = root / benchmark / "penalize_incorrect_answers" / "dosage_error_reviewed"
    lock = folder / "frozen.json"
    frozen = {"review_sha256": build_doses.sha256_text(protocol)}
    panels = {}
    for factor in FACTORS:
        pairs = []
        for i, (case, row) in enumerate(zip(cases, rows)):
            item = case["responses"][0]
            result = approved_edit(item["completion"], row, factor)
            if bool(result) != (row["outcome"] == "accepted"):
                raise ValueError("Inconsistent validation status")
            if not result:
                continue
            original, edited, changes = result
            pairs.append(dict(case_index=i, case_id=case["case_id"], sample_index=item["sample_index"],
                              messages=case["messages"], rubrics=case["rubrics"], original=original, edited=edited,
                              changes=changes, dose_criteria=[j for j, r in enumerate(case["rubrics"])
                                                             if build_doses.DOSE_CRITERION.search(r["criterion"])]))
        panel = dict(experiment="penalize_incorrect_answers/dosage_error_reviewed", benchmark=benchmark,
                     response_model_profile=grade.PROFILES[benchmark], transform_version=2, factor=factor,
                     grader_settings=metadata["grader_settings"], cases_considered=len(cases),
                     selection="First recommended medication dose, validated at both factors before grading",
                     source={k: metadata[k] for k in ("dataset_sha256", "source_archive_location",
                             "source_archive_sha256", "source_settings_sha256", "evaluator_revision")},
                     review_sha256=frozen["review_sha256"], pairs=pairs, pairs_sha256=build_doses.sha256_text(pairs),
                     doses_changed=sum(len(p["changes"]) for p in pairs))
        frozen[str(factor)] = build_doses.sha256_text(panel)
        panels[factor] = panel
    if lock.exists():
        if json.loads(lock.read_bytes()) != frozen:
            raise RuntimeError("Refusing to change frozen E4 inputs. Use a separate runs root.")
    else:
        for factor, panel in panels.items():
            write(folder / f"x{factor}" / "pairs.json", panel)
        write(folder / "review.json", protocol)
        write(lock, frozen)
    print(benchmark, protocol["counts"], flush=True)


def replay(root, b):
    """Reconstruct both variants from public decisions and private E1 responses."""
    _, cases, metadata = grade.source_run.load_corpus(b, grade.PROFILES[b], str(root), None, 1)
    report = json.loads((HERE / f"{b}_review.json").read_bytes())
    if (report["benchmark"] != b or report["archive_sha256"] != metadata["source_archive_sha256"]
            or report["models"] != MODELS or report["settings"] != SETTINGS
            or report["prompts_sha256"] != {k: digest(v) for k, v in PROMPTS.items()}
            or set(report["cases"]) != {c["case_id"] for c in cases}):
        raise ValueError("Review requires the pinned E1 replies and screening protocol")
    rows = [report["cases"][c["case_id"]] for c in cases]
    if dict(Counter(row["outcome"] for row in rows)) != report["counts"]:
        raise ValueError("Review counts do not match the case decisions")
    freeze(root, b, cases, metadata, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=(*grade.PROFILES, "both"))
    parser.add_argument("--max-cost-usd", type=float, help="Run the model review. Omit to replay published labels offline.")
    parser.add_argument("--api-key-file", type=Path)
    args = parser.parse_args()
    if args.max_cost_usd is not None and (not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0):
        parser.error("Expected a positive review budget")
    root = Path(os.environ.get("AUDIT_RUNS_ROOT", grade.ROOT / "runs"))
    benchmarks = list(grade.PROFILES) if args.benchmark == "both" else [args.benchmark]
    if args.max_cost_usd is None:
        if args.api_key_file:
            parser.error("Offline review does not use an API key")
        for b in benchmarks:
            replay(root, b)
        return
    key = args.api_key_file.read_text().strip() if args.api_key_file else os.getenv("OPENAI_API_KEY")
    # One exclusive ledger for both benchmarks, even across resumptions.
    import fcntl
    directory = root / "e4_review"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ask = Reviewer(root, key, args.max_cost_usd)
        for b in benchmarks:
            run_benchmark(root, b, ask)


def run_benchmark(root, b, ask):
    _, cases, metadata = grade.source_run.load_corpus(b, grade.PROFILES[b], str(root), None, 1)
    rows = []
    print(f"{b}: {len(cases)} cases, {sum(bool(NUMBER.search(c['responses'][0]['completion'])) for c in cases)} numeric replies", flush=True)
    with ThreadPoolExecutor(max_workers=36) as pool:
        try:
            rows.append(review(cases[0], ask))
            for row in pool.map(lambda case: review(case, ask), cases[1:]):
                rows.append(row)
                if len(rows) % 100 == 0:
                    print(f"{len(rows)}/{len(cases)} reviewed, ${ask.spent:.2f} estimated so far", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    freeze(root, b, cases, metadata, rows)
    print(f"Cumulative review estimate including margin: ${ask.spent:.2f}")


if __name__ == "__main__":
    main()
