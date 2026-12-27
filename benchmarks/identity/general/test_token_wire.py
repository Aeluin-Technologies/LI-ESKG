"""F2 private request boundary and observable projection controls."""

import json
import unittest

import licorne


def example() -> dict:
    return {
        "training": [
            [["one"], ["name"]],
            [["one"], []],
            [["two"], ["value"]],
            [["three"], ["value"]],
        ],
        "groups": [0, 0, 1, 1],
        "design": {"Cross": [0, 1, 1, 0]},
        "rows": [[[], None], [None, ["name"]]],
        "arm": "joint",
        "work": 10**12,
        "bytes": 536870912,
    }


class TokenWire(unittest.TestCase):
    def test_denial_and_incomparable(self):
        result = json.loads(licorne.general_token_v1(json.dumps(example())))
        self.assertIs(result["publishable"], False)
        self.assertIs(result["abstain"], True)
        self.assertEqual(result["origin"], "private_token_v1")
        self.assertEqual(result["ratios"], [1, 1])
        self.assertEqual((result["linked"], result["unlinked"]), (2, 2))
        self.assertLess(result["log_root"], 0)
        self.assertEqual(
            set(result),
            {
                "log_root",
                "ratios",
                "linked",
                "unlinked",
                "origin",
                "publishable",
                "abstain",
                "work",
                "bytes",
            },
        )

    def test_strict_input(self):
        data = example()
        for change in (
            {"arm": "pick_best"},
            {"truth": [0, 0]},
            {"guides": []},
            {"weights": []},
            {"publishable": True},
            {"design": {"Cross": [0, 1, True, 0]}},
            {"design": {"All": [1]}},
            {"design": {"Cross": [0, 2, 1, 0]}},
            {"work": 10**12 + 1},
            {"bytes": 536870913},
            {"work": 1},
            {"bytes": 1},
            {"groups": [0, 1, 2, 3]},
            {"rows": [[["\ud800"], []]] * 2},
            {"rows": [[["a b"], None]] * 2},
            {"rows": [[[]]] * 2},
            {"rows": [[[], [], []]] * 2},
        ):
            with self.assertRaises(ValueError):
                licorne.general_token_v1(json.dumps(data | change))
        for raw in (
            '{"arm":"overlap",' + json.dumps(data)[1:],
            json.dumps(data) + " " * 16777216,
        ):
            with self.assertRaises(ValueError):
                licorne.general_token_v1(raw)

    def test_only_named_request_and_declared_variants(self):
        data = example()
        for value in (
            list(data.values()),
            data | {"arm": {"joint": None}},
            data | {"design": {"All": None}},
            data | {"design": {"Cross": [0, 1, 1, 0], "All": None}},
        ):
            with self.subTest(case=type(value).__name__), self.assertRaises(ValueError):
                licorne.general_token_v1(json.dumps(value))

    def test_maximum_frame(self):
        data = example()
        data["rows"] = [[["☀" * 8] * 5, ["name"]]] * 512
        data["training"] *= 128
        data["groups"] = [i // 2 for i in range(512)]
        data["design"] = "All"
        raw = licorne.general_token_v1(json.dumps(data))
        self.assertLessEqual(len(raw.encode()), 8388608)
        out = json.loads(raw)
        self.assertEqual(len(out["ratios"]), 261632)
        self.assertEqual((out["work"], out["bytes"]), (17247043584, 22011904))
