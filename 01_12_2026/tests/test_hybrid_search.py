import json
import os
import unittest

from hybrid_search import SearchConfig, load_config, reciprocal_rank_fusion


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_rrf_combines_ranks_and_is_deterministic(self):
        fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
        self.assertEqual([item for item, _ in fused], ["b", "a", "c"])
        self.assertAlmostEqual(fused[0][1], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(fused[1][1], 1 / 61)

    def test_rrf_ignores_duplicate_id_within_one_ranking(self):
        fused = reciprocal_rank_fusion([["a", "a", "b"]], k=10)
        self.assertEqual([item for item, _ in fused], ["a", "b"])
        self.assertAlmostEqual(fused[0][1], 1 / 11)
        self.assertAlmostEqual(fused[1][1], 1 / 12)


class ConfigTests(unittest.TestCase):
    def test_defaults_and_dict_overrides(self):
        config = SearchConfig.from_dict({"use_bm25": False, "use_reranker": True, "top_k": 3})
        self.assertEqual((config.use_bm25, config.use_reranker, config.top_k, config.candidate_k),
                         (False, True, 3, 50))

    def test_json_and_unknown_key(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "config.json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump({"use_bm25": True, "top_k": 4}, stream)
            self.assertEqual(SearchConfig.from_json(path).top_k, 4)
        with self.assertRaisesRegex(ValueError, "unknown search config keys"):
            SearchConfig.from_dict({"topk": 5})

    def test_invalid_values(self):
        invalid = [
            ({"top_k": 0}, ValueError),
            ({"candidate_k": 4, "top_k": 5}, ValueError),
            ({"use_bm25": "false"}, TypeError),
            ({"rrf_k": 0}, ValueError),
        ]
        for values, exception in invalid:
            with self.subTest(values=values), self.assertRaises(exception):
                SearchConfig.from_dict(values)

    def test_environment_config(self):
        original = {key: os.environ.get(key) for key in ("USE_BM25", "USE_RERANKER", "TOP_K")}
        try:
            os.environ.update({"USE_BM25": "false", "USE_RERANKER": "true", "TOP_K": "7"})
            config = load_config()
            self.assertFalse(config.use_bm25)
            self.assertTrue(config.use_reranker)
            self.assertEqual(config.top_k, 7)
        finally:
            for key, value in original.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_environment_overrides_config_file(self):
        import tempfile
        original = os.environ.get("TOP_K")
        try:
            os.environ["TOP_K"] = "6"
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "config.json")
                with open(path, "w", encoding="utf-8") as stream:
                    json.dump({"top_k": 4}, stream)
                self.assertEqual(load_config(path).top_k, 6)
        finally:
            if original is None:
                os.environ.pop("TOP_K", None)
            else:
                os.environ["TOP_K"] = original


if __name__ == "__main__":
    unittest.main()
