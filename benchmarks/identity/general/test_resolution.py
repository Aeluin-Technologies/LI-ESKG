"""Closed four-cell source design diagnostic and v1 compatibility."""

import json
import unittest

import licorne

from .test_nested import call, request


def checked(change):
    payload = request() | {"cell": "low_high"} | change
    return json.loads(licorne.general_nested_v2(json.dumps(payload)))


class ResolutionTest(unittest.TestCase):
    def test_only_cross_source_data(self):
        before = call(request() | {"cell": "low_high"})
        x = checked({})
        self.assertEqual(x.pop("origin"), "private_nested_v2")
        self.assertEqual(before.pop("origin"), "private_nested_v1")
        self.assertEqual(x.pop("resolution"), ["unordered", "unordered", "unordered"])
        self.assertEqual(x, before)
        self.assertIs(x["abstain"], True)
        self.assertIs(x["publishable"], False)

    def test_combined_resolution(self):
        for train, obs, expected in [
            ([0, 0], [1, 1], ["source_0", "source_1", "ordered"]),
            ([1, 1], [0, 1], ["source_1", "unordered", "ordered"]),
            ([1, 1], [1, 1], ["source_1", "source_1", "source_1"]),
            ([0, 1], [0, 0], ["unordered", "source_0", "ordered"]),
        ]:
            self.assertEqual(
                checked({"train_sources": train, "sources": obs})["resolution"],
                expected,
            )
        self.assertEqual(
            checked({"labels": [0, 1]})["resolution"],
            ["none", "unordered", "unordered"],
        )
        self.assertEqual(
            checked(
                {"labels": [0, 0, 0], "train_sources": [0, 1, 1], "training": [0, 0, 1]}
            )["resolution"][0],
            "ordered",
        )

    def test_refusals(self):
        one = {
            "training": [0, 0],
            "observed": [0, 0],
            "parent": [0],
            "fine": [1.0],
            "coarse": [1.0],
        }
        self.assertIs(call(request() | one)["abstain"], True)
        for change in (
            one,
            one | {"fine": [1 - 1e-13]},
            {"cell": "joint"},
            {"cell": "partial"},
            {"cell": "equal"},
            {"cell": "high"},
            {"u_labels": [0, 1]},
            {"resolution": ["ordered"] * 3},
            {"prior": [1] * 4},
            {"train_sources": [2, 0]},
            {"labels": [1, 1]},
            {"sources": [0, False]},
            {"work": 1},
            {"bytes": 1},
            {"publishable": True},
            {"selection": {"name": "fake"}},
        ):
            with self.subTest(keys=tuple(change)), self.assertRaises(ValueError):
                checked(change)
        self.assertEqual(checked(one | {"fine": [0.5]})["resolution"][0], "unordered")
        for raw in (
            json.dumps(list(request().values())),
            '{"cell":"low_low",' + json.dumps(request() | {"cell": "high_low"})[1:],
        ):
            with self.assertRaises(ValueError):
                licorne.general_nested_v2(raw)
