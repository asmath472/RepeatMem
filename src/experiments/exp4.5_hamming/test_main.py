import unittest

from main import metrics, rank_variants, summarize


class ExecutionAblationTests(unittest.TestCase):
    def test_strict_filters_partial_matches_and_idf_changes_both_rankings(self):
        # D1 and D2 satisfy the program; D3 is one bit from its truth set.
        trace = {
            "repeatmem_linked_opaque_document_ids": ["D2", "D1", "D3"],
            "repeatmem_linked_document_ids": ["specific", "common", "partial"],
            "repeatmem_ranking": [
                {"document_id": "D2", "truth_set_distance": 0, "idf_sum": 5, "strict_boolean_match": True},
                {"document_id": "D1", "truth_set_distance": 0, "idf_sum": 2, "strict_boolean_match": True},
                {"document_id": "D3", "truth_set_distance": 1, "idf_sum": 9, "strict_boolean_match": False},
            ],
        }
        rankings = rank_variants(trace)
        self.assertEqual(rankings["strict_no_idf"], ["common", "specific"])
        self.assertEqual(rankings["strict_idf"], ["specific", "common"])
        self.assertEqual(rankings["hamming_no_idf"], ["common", "specific", "partial"])
        self.assertEqual(rankings["hamming_idf"], ["specific", "common", "partial"])

    def test_inconsistent_strict_flag_fails(self):
        trace = {"repeatmem_linked_opaque_document_ids": ["D1"],
                 "repeatmem_linked_document_ids": ["doc"],
                 "repeatmem_ranking": [{"document_id": "D1", "truth_set_distance": 1,
                                         "idf_sum": 2, "strict_boolean_match": True}]}
        with self.assertRaisesRegex(ValueError, "strict-match"):
            rank_variants(trace)

    def test_short_native_budget_preserves_existing_ndcg_convention(self):
        scores = metrics(["a", "b", "c"], ["a", "b", "c"], budget=2)
        self.assertAlmostEqual(scores["recall_at_10_pct"], 200 / 3)
        self.assertEqual(scores["ndcg_at_10_pct"], 100)
        self.assertEqual(scores["fc_at_10_pct"], 0)

    def test_combinations_have_equal_weight_and_empty_oracles_are_excluded(self):
        rows = []
        for variant in ("strict_no_idf", "strict_idf", "hamming_no_idf", "hamming_idf"):
            for benchmark, values in (("large", [100, 100, None]), ("small", [0])):
                for value in values:
                    rows.append({"benchmark": benchmark, "baseline": "a_mem", "variant": variant,
                                 "gold_count": int(value is not None), "recall_at_10_pct": value,
                                 "ndcg_at_10_pct": value, "fc_at_10_pct": value})
        _, overall = summarize(rows)
        for row in overall:
            self.assertEqual(row["ndcg_at_10_pct"], 50)


if __name__ == "__main__":
    unittest.main()
