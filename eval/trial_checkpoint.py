"""Persist one independent golden run on the results PVC across Gemini quota windows."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo


def write_json(path: Path, value: object) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False)
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


class TrialCheckpoint:
    def __init__(self, path: Path, golden: Path, api: str, trace_dir: Path) -> None:
        self.path = path
        self.trace_dir = trace_dir
        self.service = (urlsplit(api).hostname or "").split(".")[0]
        self.identity = {
            "service": api, "collection": os.environ["CHROMA_COLLECTION"],
            "embedding_model": os.environ["EMBED_MODEL"], "model": os.environ["LLM_MODEL"],
            "provider": os.environ.get("TRIAL_PROVIDER", "hosted"), "cache": "disabled",
            "parameters": {"top_k": int(os.environ["TOP_K"]), "temperature": float(os.environ["TEMPERATURE"])},
            "chunks": [int(os.environ["CHUNK_SIZE"]), int(os.environ["CHUNK_OVERLAP"])],
            "eval_image": os.environ["TRIAL_EVAL_IMAGE"], "api_image": os.environ["TRIAL_API_IMAGE"],
            "golden_sha256": hashlib.sha256(golden.read_bytes()).hexdigest(),
            "corpus_sha256": hashlib.sha256((Path(os.environ["CORPUS_DIR"]) / "_index.json").read_bytes()).hexdigest(),
        }
        self.data = {"identity": self.identity, "rows": [], "retry_at": None, "quota_day": None}
        if path.exists():
            self.data = json.loads(path.read_text())
            if self.data["identity"] != self.identity:
                raise ValueError(f"Trial inputs changed. Start a separate checkpoint from {path}")
        else:
            write_json(path, self.data)

    def trace(self, row: dict) -> dict:
        rid = row["response"]["request_id"]
        for path in sorted(self.trace_dir.glob(f"{self.service}-*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            with path.open(encoding="utf-8") as lines:
                for line in lines:
                    if rid not in line:
                        continue
                    trace = json.loads(line)
                    if trace["trace_id"] != rid:
                        continue
                    for key in ("collection", "embedding_model", "model", "provider", "cache", "parameters"):
                        if trace.get(key) != self.identity[key]:
                            raise ValueError(f"{rid}: unexpected {key} in API trace")
                    if trace["query"] != row["question"] or trace["response"] != row["response"]:
                        raise ValueError(f"{rid}: trace and measured API exchange differ")
                    return trace
        raise ValueError(f"Missing persistent API trace for {rid} on {self.service}")

    def record(self, row: dict) -> bool:
        """Return False only for a traced HTTP 429. Other model failures stay in the scored run."""
        trace = self.trace(row)
        traces = self.path.parent / "live-traces"
        traces.mkdir(exist_ok=True)
        write_json(traces / (trace["trace_id"] + ".json"), trace)
        limited = "generation:rate_limited" in trace["guardrails"]
        if limited:
            now = datetime.now(timezone.utc)
            pacific = ZoneInfo("America/Los_Angeles")
            day = now.astimezone(pacific).date()
            retry = now + timedelta(seconds=90)
            if self.data["quota_day"] == str(day):
                retry = datetime.combine(day + timedelta(days=1), time(0, 5), pacific)
            self.data.update(quota_day=str(day), retry_at=retry.astimezone(timezone.utc).isoformat())
            with self.path.with_suffix(".quota.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps({"id": row["id"], "request_id": trace["trace_id"],
                                  "time": now.isoformat(), "retry_at": self.data["retry_at"]}), file=log)
        else:
            self.data["rows"].append(row)
            self.data.update(quota_day=None, retry_at=None)
        write_json(self.path, self.data)
        return not limited
