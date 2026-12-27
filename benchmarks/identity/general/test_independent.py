"""Private I1 boundary, replay and identity semantics."""

import json
import unittest
from unittest.mock import patch

import licorne
import numpy as np

from .methods import PRIORS
from .scale import sample


def request() -> dict:
    _, projection = sample(2)
    projection["states"] = projection["states"][:1]
    projection["classes"] = [0]
    projection["scenarios"][0]["prior"] = [1.0]
    return {
        "selection": {"profile": "custom_partition_model", "prior": PRIORS[2]},
        "projection": projection,
        "queries": [(0, 1)],
        "seed": 20270105,
        "draws": 4096,
        "attempts": 131072,
        "work": 10**12,
        "bytes": 536870912,
    }


def run(data: dict) -> dict:
    return json.loads(licorne.general_independent_v1(json.dumps(data)))


class Independent(unittest.TestCase):
    def test_one_trajectory_does_not_identify_an_entity(self) -> None:
        data = request()
        out = run(data)
        self.assertEqual(out, run(data))
        self.assertEqual(out["origin"], "private_independent_v1")
        self.assertIs(out["publishable"], False)
        self.assertIs(out["abstain"], True)
        self.assertLessEqual(out["attempts"], out["generated"])
        self.assertLess(out["generated"] - out["attempts"], 128)
        self.assertEqual(len(out["worlds"]), 4096)
        self.assertEqual(set(map(tuple, out["worlds"])), {(0, 0), (0, 1)})
        self.assertEqual(set(out["scenarios"]), {0})
        self.assertEqual(len(out["tails"]), 4096)
        self.assertTrue(np.allclose(out["tails"], [1 / 3, 2 / 3], rtol=0, atol=1e-14))
        self.assertLess(abs(out["worlds"].count([0, 0]) / 4096 - 1 / 3), 0.04)
        self.assertEqual(run(data | {"bytes": out["bytes"], "work": out["work"]}), out)
        for k in ("bytes", "work"):
            with self.assertRaises(ValueError):
                run(data | {k: out[k] - 1})

    def test_fail_closed(self) -> None:
        data = request()
        for change in (
            {"queries": []},
            {"queries": [[0, 1], [0, 1]]},
            {"queries": [[1, 0]]},
            {"queries": [[0, 2]]},
            {"queries": [[0, 0]]},
            {"draws": 0},
            {"draws": 4097},
            {"attempts": 4095},
            {"attempts": 131073},
            {"seed": -1},
            {"seed": True},
            {"seed": 2**64},
            {"gamma": "secret"},
            {"log_mass": []},
            {"work": 10**12 + 1},
            {"bytes": 536870913},
        ):
            with self.assertRaisesRegex(ValueError, "^invalid independent request$"):
                run(data | change)
        for prior in (
            PRIORS[1],
            PRIORS[3],
            PRIORS[4],
            PRIORS[0] | {"theta_ppm": 1},
            PRIORS[2] | {"discount_ppm": 1},
        ):
            with self.assertRaises(ValueError):
                run(data | {"selection": data["selection"] | {"prior": prior}})
        text = json.dumps(data)
        for raw in (
            json.dumps(list(data.values())),
            '{"seed":1,' + text[1:],
            text + " garbage",
        ):
            with self.assertRaises(ValueError):
                licorne.general_independent_v1(raw)
        with self.assertRaisesRegex(ValueError, "^independent attempts exhausted$"):
            run(data | {"attempts": 4096})

    def test_interruption_aborts_the_whole_run(self) -> None:
        with patch("numpy.random.default_rng") as rng:
            rng.return_value.standard_gamma.side_effect = KeyboardInterrupt("secret")
            with self.assertRaisesRegex(
                KeyboardInterrupt, "^independent simulation cancelled$"
            ):
                run(request())

    def test_bad_gamma_batch_is_never_returned(self) -> None:
        with patch("numpy.random.default_rng") as rng:
            for batch in (
                np.ones((1, 128)),
                np.ones(128),
                np.zeros((128, 1)),
                np.full((128, 1), np.inf),
                np.full((128, 1), np.nan),
            ):
                rng.return_value.standard_gamma.return_value = batch
                with self.assertRaisesRegex(
                    ValueError, "^independent numerical failure$"
                ):
                    run(request())
            rng.return_value.standard_gamma.side_effect = RuntimeError("secret")
            with self.assertRaisesRegex(ValueError, "^independent numerical failure$"):
                run(request())
