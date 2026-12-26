"""An authorized research projection has no journal or publication port."""

import json
import unittest

import licorne


class PopulationBridge(unittest.TestCase):
    def test_sparse_replay_is_global_and_rejects_bad_manifests(self) -> None:
        request = {
            "selection": {
                "profile": "standard_entity_resolution",
                "prior": {"family": "esc-geometric-v1", "success_ppm": 700000},
            },
            "n": 504,
            "edges": [[0, 1, 1.0]],
            "queries": [[0, 503]],
            "background": 0.0,
            "budget": {
                "chains": 2,
                "burn": 2,
                "draws": 3,
                "seed": 42,
                "work": 100000000,
                "bytes": 16777216,
            },
        }
        wire = json.dumps(request)
        result = json.loads(licorne.population_sample(wire))
        self.assertEqual(len(result["worlds"]), 6)
        self.assertTrue(all(len(z) == 504 for z in result["worlds"]))
        self.assertGreater(result["probabilities"][0], 0.0)
        self.assertEqual(result, json.loads(licorne.population_sample(wire)))
        changes: tuple[dict[str, object], ...] = (
            {"n": 4097},
            {"budget": {}},
            {"accept": True},
            {"queries": [[1, 0]]},
        )
        for change in changes:
            with self.assertRaises(ValueError):
                licorne.population_sample(json.dumps(request | change))
