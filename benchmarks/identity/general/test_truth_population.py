"""T4 comparison admission and pooled arithmetic outside measured jobs."""

import hashlib
import json
import unittest
from copy import deepcopy

from . import truth_population as t4
from .truth_overlap import summarize
from .truth_scale import reservation, sample


def _report(n: int) -> dict:
    work, space = reservation(n)
    return {
        "origin": "set_trajectory_v1",
        "publishable": False,
        "abstain": True,
        "known_at": 330,
        "method": "indexed_collapsed",
        "scenario_count": 2,
        "scenarios": [0] * 4096,
        "worlds": [list(range(n))] * 4096,
        "masses": [1 / 4096] * 4096,
        "probabilities": [0.2] * 16,
        "complements": [0.8] * 16,
        "anchor": {"log_states": [-1.0] * 4, "disagrees": [0.2, 0.8]},
        "work": work,
        "bytes": space,
    }


class Population(unittest.TestCase):
    def test_only_selection_changes(self) -> None:
        data, labels = sample(504)
        a = t4.prepare(data, "mep")
        b = t4.prepare(data, "dp")
        self.assertNotEqual(a["selection"], b["selection"])
        self.assertEqual(t4.fingerprint(a), t4.fingerprint(b))
        canonical = json.dumps(
            {k: v for k, v in a.items() if k != "selection"},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        self.assertEqual(
            t4.fingerprint(a), hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        )
        reversed_labels = tuple(reversed(labels))
        self.assertTrue(labels != reversed_labels)
        self.assertEqual(t4.fingerprint(a), t4.fingerprint(t4.prepare(data, "mep")))
        self.assertNotIn("labels", canonical)
        self.assertEqual(
            t4.fingerprint(dict(reversed(list(a.items())))), t4.fingerprint(a)
        )
        for key in ("guides", "queries", "projection", "anchor", "budget"):
            changed = dict(a)
            changed[key] = None
            self.assertNotEqual(t4.fingerprint(a), t4.fingerprint(changed))

    def test_prior_is_checked_even_though_excluded_from_hash(self) -> None:
        data, _ = sample(504)
        for arm in ("dp", "mep"):
            req = t4.prepare(data, arm)
            t4.validate_request(req, arm)
            for key, bad in (
                ("discount_ppm", False),
                ("discount_ppm", 101),
                ("unknown", 1),
            ):
                changed = deepcopy(req)
                changed["selection"]["prior"][key] = bad
                with self.assertRaises(ValueError):
                    t4.validate_request(changed, arm)
            with self.assertRaises(ValueError):
                t4.validate_request(req, "dp" if arm == "mep" else "mep")
            req["queries"][0] = (False, 2)
            with self.assertRaises(ValueError):
                t4.validate_request(req, arm)
        with self.assertRaises(ValueError):
            t4.prepare(data, "unknown")

    def test_preserve_equal_draws_and_refuse_malformed_records(self) -> None:
        report = _report(504)
        t4.validate_report(report, 504)
        for key, bad in (
            ("scenarios", [False] * 4096),
            ("masses", [1 / 4096] * 4095),
            ("masses", [1 / 4096 + 1e-14] * 4096),
            ("worlds", report["worlds"][:-1]),
            ("publishable", True),
            ("abstain", False),
            ("work", 0),
            ("bytes", 0),
            ("probabilities", [0.0] * 16),
            ("method", "exact"),
        ):
            with self.assertRaises(ValueError):
                t4.validate_report(report | {key: bad}, 504)

    def test_cumulative_frame_and_chain_agreement(self) -> None:
        self.assertGreater(sum(t4.DENOMINATORS[4096]) * 4096, 2**32)
        _, labels = sample(504)
        singletons = list(range(504))
        worlds = [singletons] * 2048 + [[0] * 504] * 2048
        values = summarize(labels, worlds, chains=4)
        t4.reconcile(values, 504)
        self.assertEqual(values["global"]["recall"], 0.5)
        self.assertIsNone(values["global"]["false_long_long"]["rate"])
        self.assertIsNone(values["chains"][0]["precision"])
        corrupt = deepcopy(values)
        corrupt["chains"][0] = corrupt["chains"][2]
        with self.assertRaises(ValueError):
            t4.reconcile(corrupt, 504)
        values["global"]["false_long_long"]["rate"] = 0.0
        with self.assertRaises(ValueError):
            t4.reconcile(values, 504)

    def test_output_limits_and_veto(self) -> None:
        record = json.loads(
            t4.envelope({"eligible": True, "abstain": False, "publication": True})
        )
        self.assertEqual(record["protocol"], "T4_population")
        self.assertIs(record["eligible"], False)
        self.assertIs(record["abstain"], True)
        self.assertIs(record["publication"], False)
        for payload in ({"v": float("inf")}, {"v": "0" * (256 << 10)}):
            with self.assertRaises(ValueError):
                t4.envelope(payload)
