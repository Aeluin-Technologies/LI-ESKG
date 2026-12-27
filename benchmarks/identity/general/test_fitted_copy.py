"""Private F3 boundary checks."""

import json
import unittest

import licorne

from .test_token_wire import example


def sample() -> dict:
    data = example()
    del data["arm"]
    data["rows"] = data["training"]
    return data


class StrengthTests(unittest.TestCase):
    def test_normalization_and_origin(self):
        data = sample()
        old = json.loads(licorne.general_token_v1(json.dumps(data | {"arm": "joint"})))
        alternatives = []
        for tag in ("half", "unit", "three_halves", "double"):
            request = data | {"strength": tag}
            raw = json.dumps(request)
            new = json.loads(licorne.general_token_strength_v1(raw))
            self.assertEqual(new.pop("strength"), tag)
            self.assertEqual(new.pop("origin"), "private_token_strength_v1")
            alternatives.append(new["ratios"])
            if tag == "unit":
                self.assertEqual(new, {k: v for k, v in old.items() if k != "origin"})
            self.assertIs(new["abstain"], True)
            self.assertIs(new["publishable"], False)
            with self.assertRaises(ValueError):
                licorne.general_token_v1(raw)
        self.assertEqual(len(set(map(tuple, alternatives))), 4)

    def test_refusal(self):
        data = sample() | {"strength": "unit"}
        for change in (
            {"arm": "joint"},
            {"strength": 1},
            {"strength": "one"},
            {"strength": {"unit": None}},
            {"work": 1},
            {"bytes": 1},
            {"design": {"All": None}},
            {"rows": data["rows"] * 129},
            {"guide": []},
            {"truth": []},
            {"publishable": True},
            {"groups": [0, 1, 2, 3]},
            {"rows": [[[], [], []]] * 2},
        ):
            with self.assertRaises(ValueError):
                licorne.general_token_strength_v1(json.dumps(data | change))
        for raw in (
            json.dumps(sample()),
            json.dumps(list(data.values())),
            '{"strength":"unit",' + json.dumps(data)[1:],
            json.dumps(data) + " " * 16777216,
        ):
            with self.assertRaises(ValueError):
                licorne.general_token_strength_v1(raw)
