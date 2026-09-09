"""Tests for the active HippoRAG-style OpenIE index constructor."""

import tempfile
import unittest
from pathlib import Path

from methods.common import SAFE_CORPUS_VERSION
from methods.memconstruct import (
    BuildConfig,
    RepeatIndexBuilder,
    aggregate_phrase_index,
    build_index_payload,
    ner_messages,
    normalize_phrase,
    triple_messages,
)
from methods.meminference import RepeatIndex


def safe_corpus():
    return {
        "schema_version": SAFE_CORPUS_VERSION,
        "construction_policy": {},
        "corpora": {
            "q1": [
                {
                    "document_id": "S0001",
                    "date": "2026/01/01",
                    "user_utterances": ["My cat Luna has sensitive skin."],
                },
                {
                    "document_id": "S0002",
                    "date": "2026/01/02",
                    "user_utterances": ["I bought a bicycle."],
                },
                {
                    "document_id": "S0003",
                    "date": "2026/01/03",
                    "user_utterances": ["Luna eats salmon food now."],
                },
            ]
        },
    }


class ScriptedOpenIEClient:
    def __init__(self):
        self.calls = []

    def chat_json(
        self, *, stage, model, messages, max_completion_tokens, reasoning_effort
    ):
        self.calls.append(stage)
        if stage == "repeatmem_openie_ner":
            index = self.calls.count(stage)
            values = {
                1: ["Luna"],
                2: ["bicycle"],
                3: ["Luna", "salmon food"],
            }
            return {"named_entities": values[index]}, {"stage": stage}
        if stage == "repeatmem_openie_triples":
            index = self.calls.count(stage)
            values = {
                1: [["Luna", "has", "sensitive skin"]],
                2: [["user", "bought", "bicycle"]],
                3: [["LUNA", "eats", "salmon food"]],
            }
            return {"triples": values[index]}, {"stage": stage}
        raise AssertionError(stage)


class FailingClient:
    def chat_json(self, **kwargs):
        raise AssertionError("valid caches should prevent OpenIE calls")


class OpenIEConstructionTest(unittest.TestCase):
    def config(self):
        return BuildConfig(extractor_model="test-openie", workers=1)

    def build(self, root, client=None):
        safe = safe_corpus()
        client = client or ScriptedOpenIEClient()
        builder = RepeatIndexBuilder(
            client, self.config(), artifact_root=root, force=False
        )
        rows, report = builder.build_corpus("q1", safe["corpora"]["q1"])
        payload = build_index_payload(
            safe_corpus=safe,
            rows_by_corpus={"q1": rows},
            config=self.config(),
        )
        return RepeatIndex(payload), report, client

    def test_openie_prompts_are_one_shot_and_ner_conditioned(self):
        chunk = {"user_text": "Luna eats salmon."}
        ner = ner_messages(chunk)
        self.assertEqual(
            [message["role"] for message in ner],
            ["system", "user", "assistant", "user"],
        )
        triples = triple_messages(chunk, ["Luna"])
        self.assertEqual(
            [message["role"] for message in triples],
            ["system", "user", "assistant", "user"],
        )
        self.assertIn('"named_entities": ["Luna"]', triples[-1]["content"])

    def test_two_stage_build_and_mechanical_phrase_aggregation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index, report, client = self.build(root)
            rows = index.rows("q1")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["normalized_phrase"], "luna")
            self.assertEqual(
                [posting["document_id"] for posting in rows[0]["postings"]],
                ["S0001", "S0003"],
            )
            self.assertEqual(report["triple_count"], 3)
            self.assertEqual(
                client.calls,
                ["repeatmem_openie_ner"] * 3
                + ["repeatmem_openie_triples"] * 3,
            )
            for name in (
                "openie_results.json",
                "phrase_occurrences.json",
                "inverted_index.json",
                "build_report.json",
            ):
                self.assertTrue((root / "q1" / name).is_file(), name)
            self.assertFalse(
                index.payload["construction_policy"]["semantic_entity_merging"]
            )

    def test_valid_openie_cache_prevents_model_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, _, _ = self.build(root)
            second, report, _ = self.build(root, FailingClient())
            self.assertEqual(second.rows("q1"), first.rows("q1"))
            self.assertEqual(report["ner_cache_hits"], 3)
            self.assertEqual(report["triple_cache_hits"], 3)

    def test_normalization_does_not_semantically_merge(self):
        self.assertEqual(normalize_phrase("  LUNA's-cat! "), "luna s cat")
        rows, audit = aggregate_phrase_index(
            [
                {
                    "document_id": "S0001",
                    "source_id": "a",
                    "triples": [["Luna", "is", "cat"]],
                },
                {
                    "document_id": "S0002",
                    "source_id": "b",
                    "triples": [["LUNA", "eats", "fish"]],
                },
                {
                    "document_id": "S0003",
                    "source_id": "c",
                    "triples": [["the cat", "sleeps in", "basket"]],
                },
            ]
        )
        self.assertEqual([row["normalized_phrase"] for row in rows], ["luna"])
        the_cat = next(
            row for row in audit if row["normalized_phrase"] == "the cat"
        )
        self.assertFalse(the_cat["retained"])


if __name__ == "__main__":
    unittest.main()
