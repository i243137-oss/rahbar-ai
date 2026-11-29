"""Regression tests for preserving independent observations across quota resets."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from trial_checkpoint import TrialCheckpoint


class TrialProgressTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.golden = self.root / "golden.jsonl"
        self.golden.write_text('{"id":"q01"}\n')
        (self.root / "_index.json").write_text("[]")
        environment = patch.dict("os.environ", {
            "CHROMA_COLLECTION": "candidate", "EMBED_MODEL": "embedding", "LLM_MODEL": "gemini",
            "TOP_K": "5", "TEMPERATURE": "0.2", "CHUNK_SIZE": "400", "CHUNK_OVERLAP": "80",
            "TRIAL_EVAL_IMAGE": "eval:test", "TRIAL_API_IMAGE": "api:test", "CORPUS_DIR": str(self.root),
        })
        environment.start()
        self.addCleanup(environment.stop)

    def checkpoint(self):
        return TrialCheckpoint(self.root / "progress.json", self.golden, "http://api-candidate:8000", self.root)

    def exchange(self, rid, actions, **changes):
        row = {"id": "q01", "question": "Example?", "response": {"request_id": rid}}
        trace = {"trace_id": rid, "query": row["question"], "response": row["response"],
                 "guardrails": actions, "cache": "disabled", "model": "gemini", "provider": "hosted",
                 "collection": "candidate", "embedding_model": "embedding",
                 "parameters": {"top_k": 5, "temperature": 0.2}, **changes}
        with (self.root / "api-candidate-test.jsonl").open("a") as log:
            print(json.dumps(trace), file=log)
        return row

    def test_quota_retries_do_not_count_as_observations(self):
        self.assertFalse(self.checkpoint().record(self.exchange("attempt1", ["generation:rate_limited"])))
        first_retry = self.checkpoint().data["retry_at"]
        self.assertFalse(self.checkpoint().record(self.exchange("attempt2", ["generation:rate_limited"])))
        saved = self.checkpoint().data
        self.assertNotEqual(saved["retry_at"], first_retry)
        self.assertEqual(saved["rows"], [])
        self.assertEqual(len((self.root / "progress.quota.jsonl").read_text().splitlines()), 2)
        response = self.exchange("actual", [])
        self.assertTrue(self.checkpoint().record(response))
        self.assertEqual(self.checkpoint().data["rows"], [response])
        self.assertIsNone(self.checkpoint().data["retry_at"])
        self.assertTrue((self.root / "live-traces/attempt1.json").exists())

    def test_quality_failure_counts_but_wrong_configuration_is_rejected(self):
        row = self.exchange("invalid-generation", ["generation:invalid_response"])
        self.assertTrue(self.checkpoint().record(row))
        with self.assertRaisesRegex(ValueError, "unexpected collection"):
            self.checkpoint().record(self.exchange("other", [], collection="live"))
        self.assertEqual(self.checkpoint().data["rows"], [row])
        self.golden.write_text('{"id":"changed"}\n')
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            self.checkpoint()
