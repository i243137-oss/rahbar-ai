"""Collect two runs of live answer and offline retrieval/embedding evidence."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from assemble_release_report import assemble_report

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "corpus" / "raw"


def offline_benchmark(directory: Path, golden: Path) -> bool:
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "offline"
    if not output.is_dir():
        with tempfile.TemporaryDirectory(dir=directory, prefix=".offline-") as temp:
            staged = Path(temp) / "offline"
            result = subprocess.run([
                sys.executable, "-u", str(HERE / "run_reproducibility.py"),
                "--golden", str(golden), "--results-dir", str(staged),
            ], check=False)
            if result.returncode not in (0, 1) or not (staged / "reproducibility_report.json").is_file():
                raise RuntimeError("Offline evaluation stopped before finishing both iterations")
            embeddings = sorted(staged.glob("embedding_eval_report_*.json"))
            retrievals = sorted(staged.glob("retrieval_eval_report_*.json"))
            model = os.environ["EMBED_MODEL"]
            if len(embeddings) != 2 or len(retrievals) != 2:
                raise RuntimeError("Both iterations require their own embedding and retrieval reports")
            for file in embeddings:
                if json.loads(file.read_text())["summary"]["model"] != model:
                    raise RuntimeError(f"Unexpected embedding model in {file.name}")
            for file in retrievals:
                report = json.loads(file.read_text())
                if report["embed_model"] != model or Path(report["corpus_dir"]).resolve() != CORPUS:
                    raise RuntimeError(f"Unexpected model or corpus in {file.name}")
            staged.rename(output)
    return json.loads((output / "reproducibility_report.json").read_text())["reproducibility_passed"]


def wait_for_quota(checkpoint: Path) -> None:
    if checkpoint.is_file():
        retry_at = json.loads(checkpoint.read_text())["retry_at"]
        if retry_at:
            retry = datetime.fromisoformat(retry_at)
            seconds = (retry - datetime.now(timezone.utc)).total_seconds()
            if seconds > 0:
                print(f"Gemini quota wait until {retry_at}. Progress is saved in {checkpoint}.", flush=True)
                time.sleep(seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--resume-dir", type=Path, help="Stable trial directory on the results PVC")
    args = parser.parse_args()

    entries = json.loads((CORPUS / "_index.json").read_text(encoding="utf-8"))
    if not entries or any(not (CORPUS / item["file"]).is_file() for item in entries):
        parser.error("The mounted corpus is missing approved documents.")
    model = os.environ["EMBED_MODEL"]
    tags = httpx.get(os.environ["OLLAMA_URL"].rstrip("/") + "/api/tags", timeout=10)
    tags.raise_for_status()
    if model == "dummy-768" or not any(
        entry["name"] in {model, f"{model}:latest"} for entry in tags.json()["models"]
    ):
        parser.error(f"The configured embedding model {model} is unavailable.")

    directory = args.resume_dir or args.results
    directory.mkdir(parents=True, exist_ok=bool(args.resume_dir))
    lock = (directory / ".eval.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    golden = HERE / "golden.jsonl"
    answers = []
    answer_checks_passed = True
    for run in (1, 2):
        report_path = directory / f"answers-{run}.json"
        checkpoint = directory / f"progress-{run}.json"
        options = ["--checkpoint", str(checkpoint)] if args.resume_dir else []
        while True:
            if args.resume_dir:
                wait_for_quota(checkpoint)
            result = subprocess.run([
                sys.executable, "-u", str(HERE / "run_eval.py"),
                "--api", args.api, "--golden", str(golden),
                "--baseline", str(directory / "no-baseline.json"),
                "--timeout", "420", "--details", "--out", str(report_path), *options,
            ], check=False)
            if result.returncode != 75 or not args.resume_dir:
                break
            # Use any provider downtime for the real, independent embedding and retrieval tests.
            offline_benchmark(directory, golden)
        if result.returncode not in (0, 1) or not report_path.exists():
            raise RuntimeError(f"Answer evaluation stopped before writing {report_path}")
        answers.append(json.loads(report_path.read_text(encoding="utf-8")))
        answer_checks_passed = answer_checks_passed and result.returncode == 0

    offline_passed = offline_benchmark(directory, golden)
    offline_dir = directory / "offline"
    retrieval_reports = sorted(offline_dir.glob("retrieval_eval_report_*.json"))
    if len(retrieval_reports) != 2:
        raise RuntimeError("Offline evaluation did not finish both iterations.")
    for run, (path, live) in enumerate(zip(retrieval_reports, answers), 1):
        retrieval = json.loads(path.read_text(encoding="utf-8"))
        if retrieval["embed_model"] != model or Path(retrieval["corpus_dir"]).resolve() != CORPUS:
            raise RuntimeError(f"Offline run {run} did not use the configured model and corpus.")
        combined = assemble_report(retrieval, live, {})
        (directory / f"review-needed-{run}.json").write_text(
            json.dumps(combined, indent=2) + "\n", encoding="utf-8",
        )

    fields = ("recall@3", "recall@5", "citation_validity", "abstention_correctness",
              "latency_p50_seconds", "latency_p95_seconds")
    deltas = {
        name: answers[1][name] - answers[0][name]
        if answers[0][name] is not None and answers[1][name] is not None else None
        for name in fields
    }
    (directory / "answer-deltas.json").write_text(json.dumps(deltas, indent=2) + "\n", encoding="utf-8")
    if args.resume_dir:
        shutil.copytree(directory, args.results, ignore=shutil.ignore_patterns(".eval.lock", ".offline-*"),
                        dirs_exist_ok=True)
    print(f"Evidence saved to {args.results}. Faithfulness review and release decision are pending.")
    return 0 if answer_checks_passed and offline_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
