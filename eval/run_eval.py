#!/usr/bin/env python3
"""Score a running RAHBAR against a golden set, and gate CI on the result (section 5).

    python eval/run_eval.py --api http://<ingress>                 # your corpus
    python eval/run_eval.py --api ... --golden eval/fixtures/golden.fixture.yaml
    python eval/run_eval.py --api ... --update-baseline            # after a deliberate improvement

Exit code 0 when every gate passes, 1 when any fails. CI relies on that exit code.

The runner sends golden questions to the API, writes results.json, and applies
the evaluation gate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, median, quantiles

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore

try:
    import requests
except ImportError:
    requests = None  # type: ignore

import yaml

HERE = Path(__file__).resolve().parent

# The gate from section 5.4. Change these only with a reason written in docs/PIPELINE.md.
MAX_RECALL5_DROP = 0.05        # recall@5 may fall at most 5 points below the baseline
MIN_CITATION_VALIDITY = 0.95   # at least 95% of citations must match retrieved passages
REQUIRED_ABSTENTION = 1.0      # every must-abstain question must be declined
FALLBACK_PREFIX = "An error occurred while generating a response from official documents."


def provider_failed(response: dict) -> bool:
    return response.get("answer", "").startswith(FALLBACK_PREFIX)


def load_golden(path: Path) -> list[dict]:
    content = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        questions = [json.loads(line) for line in content.splitlines() if line.strip()]
    else:
        data = yaml.safe_load(content) or {}
        questions = data.get("questions") or []
    if not questions:
        sys.exit(f"no questions in {path}")
    return questions


def ask(client: httpx.Client | requests.Session, api: str, question: str, timeout: float | None = None) -> dict:
    """POST one question and return the AskResponse as a dict (see api/app/schemas.py)."""
    options = {"timeout": timeout} if timeout is not None else {}
    response = client.post(f"{api.rstrip('/')}/api/ask", json={"question": question}, **options)
    response.raise_for_status()
    return response.json()


def recall_at_k(relevant: list[dict], retrieved: list[dict], k: int) -> float | None:
    """Fraction of the relevant (source, section) pairs found in the top k retrieved.
    Return None when the question has no relevant passages (must-abstain questions)."""
    if not relevant:
        return None

    expected = {(ref["source"], ref["section"].strip()) for ref in relevant}
    top_k = [(ref["source"], ref["section"].strip()) for ref in retrieved[:k]]
    hits = sum(
        any(
            source == actual_source
            and (section == actual_section or actual_section.startswith((f"{section} ", f"{section}:")))
            for actual_source, actual_section in top_k
        )
        for source, section in expected
    )
    return hits / len(expected)


def _citation_counts(response: dict) -> tuple[int, int]:
    citations = response["citations"]
    retrieved = response["retrieved"]
    valid = sum(
        any(
            citation["source"] == passage["source"]
            and citation["section"] == passage["section"]
            and (citation.get("page") is None or citation["page"] == passage.get("page"))
            for passage in retrieved
        )
        for citation in citations
    )
    return valid, len(citations)


def citation_validity(response: dict) -> float | None:
    """Fraction of the response's citations that match a passage in response['retrieved'].
    Return None when there are no citations."""
    valid, total = _citation_counts(response)
    return valid / total if total else None


def summarise(rows: list[dict]) -> dict:
    """Aggregate recall by question, citation validity by citation, and abstention."""
    results = {}
    for k in (3, 5):
        scores_by_type = defaultdict(list)
        for row in rows:
            scores = scores_by_type[row["type"]]
            if not row["must_abstain"]:
                score = recall_at_k(row["relevant"], row["response"]["retrieved"], k)
                if score is not None:
                    scores.append(score)

        scores = [score for group in scores_by_type.values() for score in group]
        results[f"recall@{k}"] = mean(scores) if scores else None
        results[f"recall@{k}_by_type"] = {
            kind: mean(group) if group else None for kind, group in scores_by_type.items()
        }

    citation_counts = [_citation_counts(row["response"]) for row in rows]
    valid_citations = sum(valid for valid, _ in citation_counts)
    total_citations = sum(total for _, total in citation_counts)
    results["citation_validity"] = valid_citations / total_citations if total_citations else None

    # Track any answers claiming to be grounded that produced zero citations
    grounded_without_citations = sum(
        1 for row in rows
        if row["response"].get("answered_from_context", False) and not row["response"].get("citations")
    )
    results["grounded_without_citations"] = grounded_without_citations

    abstentions = [
        row["response"]["answered_from_context"] is False and not provider_failed(row["response"])
        for row in rows if row["must_abstain"]
    ]
    results["abstention_correctness"] = mean(abstentions) if abstentions else None
    return results


def gate(results: dict, baseline: dict | None) -> list[str]:
    """Return one message per failed gate (section 5.4); an empty list means pass."""
    failures = []
    recall5 = results["recall@5"]
    baseline_recall5 = baseline.get("recall@5") if baseline is not None else None
    if recall5 is None:
        failures.append("Recall@5 could not be measured (no retrieval results)")
    elif baseline_recall5 is not None:
        drop = baseline_recall5 - recall5
        if drop > MAX_RECALL5_DROP and not isclose(drop, MAX_RECALL5_DROP, abs_tol=1e-12):
            failures.append(f"Recall@5 fell from {baseline_recall5:.1%} to {recall5:.1%}")

    abstention = results["abstention_correctness"]
    if abstention is None:
        failures.append("Must-abstain questions were not evaluated")
    elif abstention < REQUIRED_ABSTENTION:
        failures.append(f"Must-abstain questions answered from context (correct abstention: {abstention:.1%})")

    validity = results["citation_validity"]
    if validity is None:
        failures.append("Citation validity could not be measured (zero citations produced)")
    elif validity < MIN_CITATION_VALIDITY:
        failures.append(f"Citation validity {validity:.1%} is below {MIN_CITATION_VALIDITY:.0%}")

    if results.get("grounded_without_citations", 0) > 0:
        failures.append(
            f"{results['grounded_without_citations']} grounded answer(s) claim answered_from_context=true with 0 citations"
        )

    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAHBAR against a golden set.")
    parser.add_argument("--api", required=True, help="base URL, e.g. http://192.168.49.2")
    parser.add_argument("--host", help="Host header, when your Ingress rule names a host")
    parser.add_argument("--golden", type=Path, default=HERE / "golden.yaml")
    parser.add_argument("--baseline", type=Path, default=HERE / "baseline.json")
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    parser.add_argument("--details", action="store_true",
                        help="Include per-question observations and latency percentiles")
    parser.add_argument("--checkpoint", type=Path, help="Resume a trace-verified live release trial on the results PVC")
    parser.add_argument("--interval", type=float, default=0, help="Minimum seconds between request starts")
    parser.add_argument("--update-baseline", action="store_true",
                        help="write these results as the new baseline")
    args = parser.parse_args()

    questions = load_golden(args.golden)
    rows = []
    checkpoint = None
    if args.checkpoint:
        from trial_checkpoint import TrialCheckpoint

        checkpoint = TrialCheckpoint(args.checkpoint, args.golden, args.api, Path("/traces"))
        rows = list(checkpoint.data["rows"])
        if [r["id"] for r in rows] != [q["id"] for q in questions[:len(rows)]]:
            parser.error("Saved answers do not match this golden run in order")
        print(f"Resuming {len(rows)}/{len(questions)} verified answers.", flush=True)
    headers = {"Host": args.host} if args.host else {}
    if httpx is not None:
        client_ctx = httpx.Client(timeout=args.timeout, headers=headers)
    elif requests is not None:
        client_ctx = requests.Session()
        client_ctx.headers.update(headers)
    else:
        parser.error("Install httpx or requests to call the evaluation API.")
    with client_ctx as client:
        next_request = 0.0
        for q in questions[len(rows):]:
            time.sleep(max(0.0, next_request - time.monotonic()))
            next_request = time.monotonic() + args.interval
            started = time.perf_counter()
            response = ask(client, args.api, q["question"], timeout=args.timeout)
            row = {
                "id": q["id"], "type": q.get("type", "ordinary"),
                "question": q["question"],
                "must_abstain": bool(q.get("must_abstain", False)),
                "relevant": q.get("relevant") or [],
                "expect": q.get("expect"),
                "response": response,
                "seconds": round(time.perf_counter() - started, 2),
            }
            if checkpoint and not checkpoint.record(row):
                print(f"Provider HTTP 429 on {q['id']}. Saved {len(rows)}/{len(questions)}. "
                      f"Retry at {checkpoint.data['retry_at']}.", flush=True)
                return 75
            rows.append(row)
            print(f"  {q['id']:<5} {row['seconds']:>6.2f}s  {q['question'][:60]}", flush=True)

    try:
        results = summarise(rows)
        baseline = json.loads(args.baseline.read_text()) if args.baseline.exists() else None
        failures = gate(results, baseline)
    except NotImplementedError as exc:
        print(f"\nnot implemented yet: {exc}")
        return 2

    results["golden"] = str(args.golden)
    results["questions"] = len(rows)
    if args.details:
        results["provider_failures"] = sum(provider_failed(row["response"]) for row in rows)
        if results["provider_failures"]:
            failures.append(f"{results['provider_failures']} answers used a provider failure fallback")
        durations = [row["seconds"] for row in rows]
        results["latency_p50_seconds"] = median(durations)
        results["latency_p95_seconds"] = (
            quantiles(durations, n=100, method="inclusive")[94]
            if len(durations) > 1 else durations[0]
        )
        results["per_question"] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nresults written to {args.out}")
    if args.update_baseline:
        args.baseline.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"baseline updated: {args.baseline}")

    if failures:
        print("\nGATE FAILED")
        for message in failures:
            print(f"  - {message}")
        return 1
    print("\ngate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
