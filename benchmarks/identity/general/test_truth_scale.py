"""Protocol T1 scale admission, held-out labels and scoring checks."""

import json
import unittest
from collections import Counter

import numpy as np

from .truth_scale import comparison, envelope, prepare, reservation, sample


class TruthScale(unittest.TestCase):
    def test_registered_workloads(self) -> None:
        for n, guides, work, space in (
            (504, 8000, 2362322544, 18365952),
            (864, 8000, 4210001776, 30830592),
            (4096, 200000, 21508735344, 148879360),
        ):
            design, labels = sample(n)
            request = prepare(design)
            self.assertEqual(len(design["rows"]), n)
            self.assertEqual(len(design["states"]), 4)
            self.assertEqual(len(design["scenarios"]), 2)
            self.assertEqual(set(Counter(labels).values()), {2, 320})
            self.assertEqual(
                list(Counter(labels).values()).count(320), 6 if n == 4096 else 1
            )
            self.assertEqual(
                set(request),
                {"projection", "budget", "selection", "anchor", "guides", "queries"},
            )
            self.assertNotIn("method", request)
            self.assertEqual(len(request["guides"]), guides)
            self.assertEqual(len(request["queries"]), 16)
            self.assertEqual(request["guides"], sorted(set(request["guides"])))
            self.assertEqual(request["queries"], request["guides"][:: guides // 16])
            self.assertEqual(reservation(n), (work, space))
            self.assertLessEqual(work, request["budget"]["work"])
            self.assertLessEqual(space, request["budget"]["bytes"])
            self.assertLess(len(json.dumps(request, separators=(",", ":"))), 16 << 20)
            rows = design["rows"]
            self.assertEqual({row["source"] for row in rows}, set(range(16)))
            for row in rows:
                self.assertEqual(
                    set(row),
                    {
                        "source",
                        "valid_at",
                        "observed_at",
                        "recorded_at",
                        "context",
                        "reports",
                    },
                )
                self.assertLessEqual(row["valid_at"], row["observed_at"])
                self.assertLessEqual(row["observed_at"], row["recorded_at"])
                self.assertLessEqual(row["recorded_at"], design["known_at"])
                self.assertEqual(len(row["reports"]), 16)
            self.assertEqual(design["domains"], [2] * 16)
            self.assertGreaterEqual(rows[request["anchor"]["row"]]["valid_at"], 161)
            for i, j in request["guides"]:
                self.assertLess(i, j)
                self.assertIsNotNone(rows[i]["reports"][0])
                self.assertEqual(rows[i]["reports"][0], rows[j]["reports"][0])

    def test_replay_and_refusals(self) -> None:
        self.assertEqual(sample(504), sample(504))
        with self.assertRaises(ValueError):
            sample(510)
        with self.assertRaises(ValueError):
            reservation(4097)
        invalid, _ = sample(504)
        for row in invalid["rows"]:
            row["reports"][0] = None
        with self.assertRaises(ValueError):
            prepare(invalid)

    def test_score_uses_only_query_labels_and_preserves_impossibilities(self) -> None:
        data, labels = sample(504)
        queries = prepare(data)["queries"]
        p = np.zeros(16)
        q = np.ones(16)
        same = comparison((0,) * 504, queries, p, q)
        distinct = comparison(tuple(range(504)), queries, p, q)
        self.assertEqual(same["positive"], 16)
        self.assertEqual(same["posterior"]["log_loss"], "infinite")
        self.assertEqual(distinct["posterior"]["brier"], 0.0)
        self.assertAlmostEqual(distinct["prior"]["mean_probability"], 1 / 505)
        self.assertAlmostEqual(same["prior"]["brier"], (504 / 505) ** 2)
        with self.assertRaises(ValueError):
            comparison(labels, queries, p, p)

    def test_closed_output(self) -> None:
        payload = json.loads(envelope({"status": "test"}))
        self.assertEqual(payload["protocol"], "T1_scale")
        self.assertFalse(payload["publication"])
        self.assertFalse(payload["eligible"])
        self.assertTrue(payload["abstain"])
        with self.assertRaises(ValueError):
            envelope({"status": float("inf")})
        with self.assertRaises(ValueError):
            envelope({"status": "X" * (256 << 10)})
