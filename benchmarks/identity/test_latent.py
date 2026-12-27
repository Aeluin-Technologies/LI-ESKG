"""Oracle checks on study inputs, routing and fail-closed diagnostics."""

import json
import unittest

import licorne
import numpy as np
from latent import channel_fit, diagnose, projection, run_request, studies


class Validation(unittest.TestCase):
    def test_incomplete_or_incompatible_inputs(self) -> None:
        case = studies("known")
        req = run_request(case, "partial")
        for patch in (
            {"law": "endpoint-budget/v1"},
            {"edges": []},
            {"method": "approximate"},
            {"sources": []},
            {"channels": case.channels[:1]},
        ):
            with self.assertRaises(ValueError):
                licorne.latent_sample(json.dumps(req | patch))

    def test_indeterminate_is_not_a_pass(self) -> None:
        self.assertIsNone(diagnose(np.zeros((4, 256)))["bulk"])
        chains = np.random.default_rng(42).standard_normal((4, 512))
        self.assertGreater(diagnose(chains)["bulk"], 400)
        chains[0] += 2
        self.assertGreater(diagnose(chains)["rhat"], 1.01)

    def test_no_validation_labels_enter_fit(self) -> None:
        self.assertEqual(channel_fit([None, 1], frozenset({(0, 1)}), 4), 950000)
        self.assertGreater(
            channel_fit([1, 0], frozenset({(0, 1)}), 4),
            channel_fit([0, 0], frozenset({(0, 1)}), 4),
        )
        self.assertIsNone(projection("", 8))
        self.assertEqual(projection("alpha", 8), projection("alpha", 8))
