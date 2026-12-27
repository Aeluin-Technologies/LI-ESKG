"""Private K1 wire and admission tests."""

import json
import math
import unittest

import licorne

from .public import SPEC


def request():
    return {
        "selection": SPEC,
        "rate": "integrated",
        "training": [0, 0],
        "labels": [0, 1],
        "observed": [1, 1],
        "masses": [0.6, 0.2],
        "work": 10**10,
        "bytes": 1 << 28,
    }


def call(data):
    return json.loads(licorne.general_key_v1(json.dumps(data)))


class KeyTest(unittest.TestCase):
    def test_two_rows(self):
        result = call(request())
        self.assertEqual(result["origin"], "private_key_v1")
        self.assertFalse(result["publishable"])
        self.assertTrue(result["abstain"])
        self.assertEqual(result["groups"], [0, 0])
        self.assertEqual(len(result["tails"]), 1)
        i, j, p, q = result["tails"][0]
        self.assertEqual((i, j), (0, 0))
        # P(same)=1/3 and the integrated likelihood ratio for sameness is 1+4/3.
        self.assertAlmostEqual(p, 7 / 13, places=13)
        self.assertAlmostEqual(q, 6 / 13, places=13)
        self.assertAlmostEqual(result["prediction"][0], math.log(13 / 9), places=13)

    def test_no_hidden_selection_or_authority(self):
        for change in (
            {"rate": "test"},
            {"labels": [1, 0]},
            {"training": [0, 2]},
            {"observed": [0]},
            {"observed": [0] * 513},
            {"observed": [1, 2]},
            {"masses": [1, 1]},
            {"masses": [0.3, 1e-201]},
            {"masses": [0.2, 0.3, 0.1]},
            {"masses": [0.1, float("nan")]},
            {"work": 0},
            {"bytes": 0},
            {"selection": SPEC | {"profile": "general_clustering"}},
            {"selection": SPEC | {"profile": {"standard_entity_resolution": None}}},
            {"held": [0, 1]},
            {"eligible": True},
        ):
            with self.assertRaises(ValueError):
                call(request() | change)

    def test_rare_and_reservations(self):
        data = request() | {"masses": [0.7, 1e-190], "rate": "fixed"}
        x = call(data)
        self.assertEqual(x["tails"][0][2], 1.0)
        # RR mass 1/4, full separation mass 2/3. Ratio tends to 8 q.
        self.assertLess(abs(math.log(x["tails"][0][3]) - math.log(8e-190)), 1e-10)
        charge = {k: x[k] for k in ("work", "bytes")}
        self.assertEqual(x, call(data | charge))
        for k, v in charge.items():
            with self.assertRaises(ValueError):
                call(data | {k: v - 1})


class ProjectionTest(unittest.TestCase):
    def test_scalar_projection_and_residual(self):
        from .key_model import Dictionary, key, project
        from .sources import Row

        rows = (
            Row(0, 0, (None, "")),
            Row(1, 1, ("", "é海abcde")),
            Row(2, 1, ("é", "海")),
        )
        a = Dictionary(rows)
        self.assertEqual(project(rows), [(None, ""), ("", "é海abcd"), ("é", "海")])
        self.assertEqual(key(("", None), (3, 0)), ("", None))
        self.assertEqual(key(("abc", ""), (0, 3)), (None, ""))
        self.assertEqual(a.mass((None, "unknown"), (3, 0)), 0.5 * (1 / 3 + 2 / 5))
        p = (1 + 1 / 1112065) / 3
        self.assertAlmostEqual(
            a.mass(("é", "?"), (3, 0)),
            0.5 * (1 / 3 + 3 / 5 * p * (1 + 1 / 1112065) / 2),
        )
        self.assertAlmostEqual(
            a.mass(("é", "海"), (1, 1)),
            0.5 * (1 / 3 + 3 / 5 * p * 4 / 5 * (1 + 1 / 1112065) / 4),
        )
        with self.assertRaises(ValueError):
            project((*rows, Row(3, 0, ("x" * 65537, None))))
        with self.assertRaises(ValueError):
            project((*rows, Row(3, 0, ("x" + chr(0xD800), None))))

    def test_one_retained_table_contributes_to_two_fresh_rows(self):
        from .key_model import solve

        # Three different keys. At half retention the total evidence
        # ratio is 67/80. The link contribution is 13/80, including the
        # possibility that two fresh rows join the one retained row.
        x = solve([0, 1], [0, 1], [0, 1, 2], [0.2, 0.3, 0.4], "fixed")
        self.assertAlmostEqual(x.table[0, 0][0], 13 / 67, places=13)
        self.assertAlmostEqual(x.audit["prediction"][0], math.log(67 / 80), places=13)

    def test_saturated_and_extremes(self):
        from .key_model import solve

        for rate in ("fixed", "integrated"):
            x = solve([0] * 512, [0] * 512, [0] * 512, [1.0], rate)
            self.assertLess(abs(x.audit["training"][0]), 1e-10)
            self.assertLess(abs(x.audit["prediction"][0]), 1e-10)
            self.assertAlmostEqual(x.table[0, 0][0], 1 / 513)
            self.assertAlmostEqual(x.audit["prediction"][1], 0.5)
            self.assertAlmostEqual(
                x.audit["prediction"][2], 1 / 3 if rate == "integrated" else 1 / 4
            )
            pooled = solve([0, 1], [0, 0], list(range(512)), [1.0 / 1024] * 512, rate)
            self.assertEqual(len(pooled.table), 1)
            z = solve(
                [0, 1],
                [0, 1],
                [h for h in range(256) for _ in range(2)],
                [1 / 256] * 256,
                rate,
            )
            self.assertEqual(len(z.table), 32896)
            self.assertAlmostEqual(z.table[0, 0][0], z.table[255, 255][0])
            self.assertAlmostEqual(z.table[1, 2][0], z.table[0, 255][0])

    def test_positional_and_duplicate(self):
        original = request()
        for raw in (
            json.dumps(list(original.values())),
            json.dumps(original | {"selection": list(SPEC.values())}),
            '{"rate":"fixed",' + json.dumps(original)[1:],
            json.dumps(original | {"labels": [True, False]}),
            json.dumps(original | {"work": 10**10 + 1}),
        ):
            with self.assertRaises(ValueError):
                licorne.general_key_v1(raw)
