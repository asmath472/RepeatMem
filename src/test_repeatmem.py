"""Regression tests for RepeatMem construction, provenance, and paired retrieval.

Fixed responses validate reproducibility and integration behavior; they do not
measure the quality of live model responses.
"""

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from methods.common import (
    prepare_longmemeval,
    stable_hash,
    validate_mapping,
    validate_safe_corpus,
)
# Keep regression coverage for importing former construction artifacts.
from methods.memconstruct.repeatmem import (
    BuildConfig,
    RepeatIndexBuilder,
    build_index_payload,
    candidate_pairs,
)
from methods.meminference import (
    RepeatIndex,
    compose_retrieval,
)
from run_longmemeval import (
    answer_messages,
    cmd_augment,
    cmd_evaluate,
    file_hash,
    standardize_baseline_results,
)


def entity(name, kind, evidence, aliases=None, relation=""):
    return {
        "mention": name,
        "canonical_hint": name,
        "entity_type": kind,
        "relation_to_user": relation,
        "aliases": aliases or [],
        "attributes": {},
        "evidence": evidence,
    }


def entry():
    return {
        "question_id": "q1",
        "question": "What food does Luna eat now?",
        "answer": "salmon",
        "question_date": "2024/01/04",
        "question_type": "multi-session",
        "answer_session_ids": ["d1", "d3"],
        "haystack_session_ids": ["d1", "d2", "d3"],
        "haystack_dates": ["2024/01/01", "2024/01/02", "2024/01/03"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "My cat Luna has a skin problem."},
                {"role": "assistant", "content": "Please consult a vet."},
            ],
            [{"role": "user", "content": "I bought a bicycle."}],
            [{"role": "user", "content": "Luna eats salmon now."}],
        ],
    }


class ScriptedClient:
    def __init__(self):
        self.calls = []
        self.embedding_calls = 0

    def chat_json(self, *, stage, model, messages, max_completion_tokens, reasoning_effort):
        self.calls.append(stage)
        if stage == "repeatmem_session_local_extraction":
            index = sum(
                value == "repeatmem_session_local_extraction" for value in self.calls
            )
            source = f"S{index:04d}#C01"
            document = f"S{index:04d}"
            if index == 1:
                entities = [
                    entity(
                        "Luna",
                        "pet",
                        "My cat Luna has a skin problem.",
                        ["my cat"],
                        "the user's cat",
                    )
                ]
            elif index == 2:
                entities = [entity("bicycle", "owned object", "I bought a bicycle.")]
            elif index == 3:
                entities = [
                    entity(
                        "Luna",
                        "pet",
                        "Luna eats salmon now.",
                        ["my cat"],
                        "the user's cat",
                    )
                ]
            else:
                raise AssertionError(index)
            return {
                "sessions": [
                    {
                        "source_id": source,
                        "document_id": document,
                        "entities": entities,
                    }
                ]
            }, {"stage": stage}
        if stage == "repeatmem_pairwise_identity_verification":
            return {
                "pairs": [
                    {
                        "pair_id": "P00001",
                        "same_entity": True,
                        "confidence": 0.99,
                        "canonical_entity": "Luna, the user's cat",
                        "reason": "Same named pet and owner relationship.",
                    }
                ]
            }, {"stage": stage}
        if stage == "repeatmem_cluster_finalization":
            return {
                "clusters": [
                    {
                        "cluster_id": "C0001",
                        "include": True,
                        "canonical_entity": "Luna, the user's cat",
                        "entity_type": "pet",
                        "aliases": ["Luna", "my cat"],
                        "description": "The same pet appears in health and diet sessions.",
                        "occurrences": [
                            {"document_id": "S0001", "mention": "Luna's skin"},
                            {"document_id": "S0003", "mention": "Luna's food"},
                        ],
                    }
                ]
            }, {"stage": stage}
        if stage == "repeatmem_query_entity_selection":
            return {"related_entity_ids": ["R0001"]}, {"stage": stage}
        raise AssertionError(stage)

    def embed(self, texts, *, model, batch_size):
        self.embedding_calls += 1
        vectors = []
        for text in texts:
            vectors.append([1.0, 0.0] if "Luna" in text else [0.0, 1.0])
        return vectors, [{"stage": "embedding"}]


class FailingClient:
    def chat_json(self, **kwargs):
        raise AssertionError("cache should prevent chat calls")

    def embed(self, *args, **kwargs):
        raise AssertionError("cache should prevent embedding calls")


class RepeatMemPipelineTest(unittest.TestCase):
    def setUp(self):
        self.dataset = [entry()]
        self.safe, self.mapping = prepare_longmemeval(
            self.dataset, dataset_sha256="dataset-hash"
        )

    def config(self):
        return BuildConfig(
            extractor_model="extract",
            verifier_model="verify",
            embedding_model="embed",
            extraction_items_per_call=1,
            candidate_cosine_threshold=0.8,
            workers=1,
        )

    def build(self, root, client=None):
        client = client or ScriptedClient()
        builder = RepeatIndexBuilder(
            client, self.config(), artifact_root=root, force=False
        )
        rows, report = builder.build_corpus("q1", self.safe["corpora"]["q1"])
        payload = build_index_payload(
            safe_corpus=self.safe,
            rows_by_corpus={"q1": rows},
            config=self.config(),
        )
        return RepeatIndex(payload), report, client

    def test_true_multistage_build_and_saved_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index, report, client = self.build(root)
            rows = index.rows("q1")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["entity_id"], "R0001")
            self.assertEqual(
                [row["document_id"] for row in rows[0]["postings"]],
                ["S0001", "S0003"],
            )
            self.assertEqual(report["candidate_pair_count"], 1)
            self.assertEqual(
                client.calls,
                [
                    "repeatmem_session_local_extraction",
                    "repeatmem_session_local_extraction",
                    "repeatmem_session_local_extraction",
                    "repeatmem_pairwise_identity_verification",
                    "repeatmem_cluster_finalization",
                ],
            )
            for name in (
                "entity_cards.json",
                "candidate_pairs.json",
                "identity_decisions.json",
                "verified_clusters.json",
                "inverted_index.json",
                "build_report.json",
            ):
                self.assertTrue((root / "q1" / name).is_file(), name)
            decisions = json.loads(
                (root / "q1" / "identity_decisions.json").read_text()
            )
            self.assertTrue(decisions["pairs"][0]["accepted"])

    def test_build_cache_restores_without_model_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, _, _ = self.build(root)
            second, report, _ = self.build(root, FailingClient())
            self.assertEqual(second.rows("q1"), first.rows("q1"))
            self.assertEqual(report["extraction_cache_hits"], 3)
            self.assertEqual(report["verification_cache_hits"], 1)
            self.assertEqual(report["finalization_cache_hits"], 1)
            self.assertTrue(report["embedding_cache_hit"])

    def test_query_selection_and_answer_only_use_original_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            index, _, client = self.build(Path(directory))
            selected, trace = index.select(
                corpus_id="q1",
                query="Question: Luna's food?",
                client=client,
                model="selector",
                reasoning_effort="minimal",
                max_completion_tokens=100,
            )
            self.assertEqual(selected, ["R0001"])
            self.assertTrue(trace["selector_called"])
            messages = answer_messages(entry(), ["d1", "d3"])
            prompt = messages[-1]["content"]
            self.assertIn("My cat Luna has a skin problem.", prompt)
            self.assertIn("Luna eats salmon now.", prompt)
            self.assertNotIn(
                "The same pet appears in health and diet sessions.", prompt
            )

    def test_safe_corpus_and_mapping_validation(self):
        corpora = validate_safe_corpus(self.safe)
        self.assertEqual(list(corpora), ["q1"])
        serialized = json.dumps(self.safe)
        for forbidden in (
            '"question"',
            '"answer"',
            "answer_session_ids",
            "d1",
            "Please consult a vet",
        ):
            self.assertNotIn(forbidden, serialized)
        validate_mapping(
            self.mapping,
            safe_corpus=self.safe,
            entries=self.dataset,
            dataset_sha256="dataset-hash",
        )
        broken = json.loads(json.dumps(self.mapping))
        broken["corpora"]["q1"]["documents"][0]["original_session_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            validate_mapping(
                broken,
                safe_corpus=self.safe,
                entries=self.dataset,
                dataset_sha256="dataset-hash",
            )

    def test_segment_source_ids_are_explicitly_mapped_to_raw_sessions(self):
        segmented = entry()
        segmented["session_segments"] = [
            {
                "container_session_id": "d1",
                "neutral_source_id": "d1_part1",
                "turn_start": 0,
                "turn_end": 1,
            },
            {
                "container_session_id": "d1",
                "neutral_source_id": "d1_part2",
                "turn_start": 1,
                "turn_end": 2,
            },
        ]
        safe, mapping = prepare_longmemeval(
            [segmented], dataset_sha256="dataset-hash"
        )
        validate_mapping(
            mapping,
            safe_corpus=safe,
            entries=[segmented],
            dataset_sha256="dataset-hash",
        )
        self.assertEqual(
            mapping["corpora"]["q1"]["documents"][0]["retrieval_source_ids"],
            ["d1_part1", "d1_part2"],
        )

    def test_compose_priority_dedup_budget_sort_and_empty_fallback(self):
        rows = [
            {
                "entity_id": "R0001",
                "postings": [
                    {"document_id": "S0001", "mention": "one"},
                    {"document_id": "S0003", "mention": "three"},
                ],
            }
        ]
        mapping = {"S0001": "d1", "S0002": "d2", "S0003": "d3"}
        order = {"d1": 0, "d2": 1, "d3": 2}
        final_ids, trace = compose_retrieval(
            rows=rows,
            selected_entity_ids=["R0001"],
            opaque_to_original=mapping,
            document_order=order,
            baseline_ranked_ids=["d2", "d3", "d2"],
            top_k=3,
        )
        self.assertEqual(final_ids, ["d1", "d2", "d3"])
        self.assertEqual(trace["baseline_fill_ranked_document_ids"], ["d2"])
        self.assertFalse(trace["baseline_rank_below_top_k_used"])
        one, trace = compose_retrieval(
            rows=rows,
            selected_entity_ids=["R0001"],
            opaque_to_original=mapping,
            document_order=order,
            baseline_ranked_ids=["d2", "d3"],
            top_k=1,
        )
        self.assertEqual(one, ["d1"])
        self.assertEqual(trace["repeatmem_document_ids_excluded_by_budget"], ["d3"])
        fallback, _ = compose_retrieval(
            rows=rows,
            selected_entity_ids=[],
            opaque_to_original=mapping,
            document_order=order,
            baseline_ranked_ids=["d3", "d2"],
            top_k=2,
        )
        self.assertEqual(fallback, ["d2", "d3"])

    def test_unknown_baseline_document_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown baseline"):
            compose_retrieval(
                rows=[],
                selected_entity_ids=[],
                opaque_to_original={"S0001": "d1"},
                document_order={"d1": 0},
                baseline_ranked_ids=["not-a-document"],
                top_k=1,
            )

    def test_candidate_generation_matches_memorydata_reference(self):
        memorydata = Path("/mnt/disk1/shan/AgentMemory/MemoryData")
        if not memorydata.is_dir():
            self.skipTest("MemoryData source is unavailable")
        sys.path.insert(0, str(memorydata))
        from benchmark.longmemeval.build_repetative_memory_blind import (
            candidate_pairs as reference,
        )

        cards = [
            {
                "card_id": "E00001",
                "document_id": "S0001",
                "canonical_hint": "Luna",
                "mention": "Luna",
                "aliases": ["my cat"],
            },
            {
                "card_id": "E00002",
                "document_id": "S0002",
                "canonical_hint": "Bike",
                "mention": "Bike",
                "aliases": [],
            },
            {
                "card_id": "E00003",
                "document_id": "S0003",
                "canonical_hint": "Luna",
                "mention": "the cat",
                "aliases": ["my cat"],
            },
        ]
        old_cards = [
            {**row, "session_id": row["document_id"]} for row in cards
        ]
        vectors = [[1, 0], [0, 1], [1, 0]]
        ours = candidate_pairs(cards, vectors, neighbors=4, threshold=0.8)
        theirs = reference(old_cards, vectors, neighbors=4, threshold=0.8)
        comparable = lambda rows: [
            (
                row["pair_id"],
                row["left_index"],
                row["right_index"],
                row["embedding_cosine"],
            )
            for row in rows
        ]
        self.assertEqual(comparable(ours), comparable(theirs))


class BaselineMappingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset_path = self.root / "dataset.json"
        self.dataset_path.write_text(json.dumps([entry()]), encoding="utf-8")
        self.safe, self.mapping = prepare_longmemeval(
            [entry()], dataset_sha256=file_hash(self.dataset_path)
        )
        self.safe_path = self.root / "safe.json"
        self.mapping_path = self.root / "mapping.json"
        self.safe_path.write_text(json.dumps(self.safe), encoding="utf-8")
        self.mapping_path.write_text(json.dumps(self.mapping), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def source(self, baseline):
        names = {
            "a_mem": "Agentic_memory_a_mem",
            "mem0": "Structure_rag_mem0",
            "lightmem": "Agentic_memory_lightmem",
        }
        path = self.root / f"{baseline}.json"
        path.write_text(
            json.dumps(
                {
                    "agent_config": {
                        "agent_name": names[baseline],
                        "retrieve_num": 3,
                    },
                    "dataset_config": {
                        "include_question_date_in_query": True,
                        "test_files": str(self.dataset_path),
                    },
                    "data": [
                        {
                            "qa_pair_id": "q1",
                            "retrieved_memories": ["m2", "m3", "duplicate"],
                            "retrieved_source_id_groups": [
                                ["d2"],
                                ["d3"],
                                ["d2"],
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_all_three_native_baseline_formats_map_to_documents(self):
        for baseline in ("a_mem", "mem0", "lightmem"):
            with self.subTest(baseline=baseline):
                payload = standardize_baseline_results(
                    baseline=baseline,
                    source_path=self.source(baseline),
                    dataset_path=self.dataset_path,
                    safe_path=self.safe_path,
                    mapping_path=self.mapping_path,
                    top_k=3,
                )
                row = payload["records"][0]
                self.assertEqual(row["baseline_ranked_document_ids"], ["d2", "d3"])
                self.assertEqual(
                    row["baseline_final_chronological_document_ids"], ["d2", "d3"]
                )
                self.assertTrue(row["mapping_validation"]["all_retrieved_ids_known"])
                self.assertEqual(row["mapping_validation"]["flattened_duplicate_count"], 1)

    def test_unmapped_native_result_is_rejected(self):
        source = json.loads(self.source("mem0").read_text())
        source["data"][0]["retrieved_source_id_groups"][0] = ["unknown"]
        path = self.root / "broken.json"
        path.write_text(json.dumps(source), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not source documents"):
            standardize_baseline_results(
                baseline="mem0",
                source_path=path,
                dataset_path=self.dataset_path,
                safe_path=self.safe_path,
                mapping_path=self.mapping_path,
                top_k=2,
            )

    def test_segmented_native_provenance_maps_to_one_raw_document(self):
        segmented = entry()
        segmented["session_segments"] = [
            {
                "container_session_id": "d1",
                "neutral_source_id": "d1_part1",
                "turn_start": 0,
                "turn_end": 1,
            },
            {
                "container_session_id": "d1",
                "neutral_source_id": "d1_part2",
                "turn_start": 1,
                "turn_end": 2,
            },
        ]
        dataset_path = self.root / "segmented.json"
        dataset_path.write_text(json.dumps([segmented]), encoding="utf-8")
        safe, mapping = prepare_longmemeval(
            [segmented], dataset_sha256=file_hash(dataset_path)
        )
        safe_path = self.root / "segmented_safe.json"
        mapping_path = self.root / "segmented_mapping.json"
        safe_path.write_text(json.dumps(safe), encoding="utf-8")
        mapping_path.write_text(json.dumps(mapping), encoding="utf-8")
        source = json.loads(self.source("a_mem").read_text())
        source["dataset_config"]["test_files"] = str(dataset_path)
        source["data"][0]["retrieved_source_id_groups"] = [
            ["d1_part1", "d1_part2"],
            ["d2"],
        ]
        source_path = self.root / "segmented_a_mem.json"
        source_path.write_text(json.dumps(source), encoding="utf-8")
        payload = standardize_baseline_results(
            baseline="a_mem",
            source_path=source_path,
            dataset_path=dataset_path,
            safe_path=safe_path,
            mapping_path=mapping_path,
            top_k=2,
        )
        row = payload["records"][0]
        self.assertEqual(row["native_ranked_source_id_groups"][0], ["d1_part1", "d1_part2"])
        self.assertEqual(row["mapped_ranked_document_id_groups"][0], ["d1"])
        self.assertEqual(row["baseline_ranked_document_ids"], ["d1", "d2"])

    def test_evaluation_stage_uses_both_conditions(self):
        answers_path = self.root / "answers.json"
        answers_path.write_text(
            json.dumps(
                {
                    "schema_version": "repeatmem.answers.v1",
                    "dataset_sha256": file_hash(self.dataset_path),
                    "baseline": "a_mem",
                    "records": [
                        {
                            "corpus_id": "q1",
                            "conditions": {
                                "baseline": {
                                    "prediction": "bicycle",
                                    "document_ids": ["d2"],
                                },
                                "baseline_repeatmem": {
                                    "prediction": "salmon",
                                    "document_ids": ["d1", "d3"],
                                },
                            },
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        output = self.root / "evaluation.json"
        self.assertEqual(
            cmd_evaluate(
                Namespace(
                    dataset=self.dataset_path,
                    answers=answers_path,
                    memorydata_root=Path(
                        "/mnt/disk1/shan/AgentMemory/MemoryData"
                    ),
                    output=output,
                )
            ),
            0,
        )
        payload = json.loads(output.read_text())
        self.assertEqual(payload["paired_f1"]["wins"], 1)
        self.assertEqual(
            payload["per_query"][0]["conditions"]["baseline_repeatmem"]
            ["retrieval_metrics"]["oracle_recall"],
            1.0,
        )

    def test_augmentation_replay_runs_for_every_baseline(self):
        index_payload = {
            "schema_version": "repeatmem.v2",
            "safe_corpus_sha256": stable_hash(self.safe),
            "construction_policy": {},
            "models": {},
            "corpora": {
                "q1": {
                    "document_ids": ["S0001", "S0002", "S0003"],
                    "entities": [
                        {
                            "entity_id": "R0001",
                            "canonical_entity": "Luna",
                            "entity_type": "pet",
                            "aliases": ["my cat"],
                            "description": "sentinel entity description",
                            "postings": [
                                {"document_id": "S0001", "mention": "skin"},
                                {"document_id": "S0003", "mention": "food"},
                            ],
                        }
                    ],
                }
            },
        }
        index_path = self.root / "index.json"
        index_path.write_text(json.dumps(index_payload), encoding="utf-8")
        replay_path = self.root / "selection.json"
        replay_path.write_text(json.dumps({"q1": ["R0001"]}), encoding="utf-8")
        for baseline in ("a_mem", "mem0", "lightmem"):
            baseline_path = self.root / f"{baseline}_standard.json"
            baseline_path.write_text(
                json.dumps(
                    standardize_baseline_results(
                        baseline=baseline,
                        source_path=self.source(baseline),
                        dataset_path=self.dataset_path,
                        safe_path=self.safe_path,
                        mapping_path=self.mapping_path,
                        top_k=2,
                    )
                ),
                encoding="utf-8",
            )
            output_root = self.root / f"augmented_{baseline}"
            args = Namespace(
                dataset=self.dataset_path,
                safe_corpus=self.safe_path,
                mapping=self.mapping_path,
                index=index_path,
                baseline_retrieval=baseline_path,
                output_root=output_root,
                top_k=2,
                selection_replay=replay_path,
                selector_model="unused",
                selector_reasoning_effort="minimal",
                selector_max_completion_tokens=100,
                api_key_env="UNSET_FOR_REPLAY",
                base_url=None,
                retries=0,
            )
            self.assertEqual(cmd_augment(args), 0)
            result = json.loads((output_root / "retrieval.json").read_text())
            conditions = result["records"][0]["conditions"]
            self.assertEqual(conditions["baseline"]["document_ids"], ["d2", "d3"])
            self.assertEqual(
                conditions["baseline_repeatmem"]["document_ids"], ["d1", "d3"]
            )
            self.assertTrue(
                (output_root / "selections" / "q1.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
