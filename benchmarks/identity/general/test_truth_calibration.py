"""Only separately verified instrument stages may acquire a rate estimate."""

import json
import unittest

import licorne


def request() -> dict:
    return {
        "prior": [
            {"weight": 0.5, "stages": [{"alpha": a, "beta": 1} for _ in range(4)]}
            for a in (1, 3)
        ],
        "group": [
            {"source": i, "field": 0, "epoch": 0, "degraded": False, "evidence": e}
            for i, e in enumerate(
                (
                    {
                        "kind": "audited",
                        "members": 1,
                        "detected": 1,
                        "omitted": 1,
                        "nonmembers": 0,
                        "rejected": 0,
                        "introduced": 0,
                    },
                    {"kind": "reports_only"},
                )
            )
        ],
    }


def fit(data: dict) -> dict:
    return json.loads(
        licorne.general_truth_calibrate_v1(json.dumps(data, allow_nan=False))
    )


class AuditedStages(unittest.TestCase):
    def test_denominators(self) -> None:
        result = fit(request())
        self.assertIs(result["abstain"], True)
        self.assertIs(result["publishable"], False)
        self.assertEqual(result["origin"], "stage_audit_v1")
        self.assertAlmostEqual(result["weights"][0], 4 / 13)
        audited, unknown = result["strata"]
        self.assertEqual(unknown, [{"status": "unidentified"}] * 4)
        self.assertEqual(audited[0]["trials"], 1)
        self.assertEqual(audited[2]["trials"], 1)
        self.assertEqual(audited[1], {"status": "no_trials"})
        self.assertEqual(audited[3], {"status": "no_trials"})
        self.assertGreater(audited[0]["variance"], 0)
        self.assertAlmostEqual(audited[0]["mean"], (4 * 2 / 3 + 9 * 4 / 5) / 13)
        d = request()
        del d["group"][0]
        self.assertEqual(fit(d)["weights"], [0.5, 0.5])
        self.assertEqual(fit(d)["strata"], [unknown])

    def test_closed_schema(self) -> None:
        for bad in (
            {"publishable": True},
            {"receipts": []},
            {"truth": [1]},
            {"group": []},
            {"prior": []},
            {"weights": [0.5, 0.5]},
        ):
            with self.assertRaises(ValueError):
                fit(request() | bad)
        for key, value in (
            ("source", 0),
            ("field", 16),
            ("epoch", 64),
            ("degraded", 1),
            ("evidence", {"kind": "reports_only", "members": 1}),
        ):
            d = request()
            d["group"][1][key] = value
            with self.assertRaises(ValueError):
                fit(d)
        for key, value in (
            ("detected", 0),
            ("omitted", 2),
            ("members", 1_000_000),
            ("introduced", 1),
            ("rejected", -1),
        ):
            d = request()
            d["group"][0]["evidence"][key] = value
            with self.assertRaises(ValueError):
                fit(d)
        for raw in (
            "[]",
            '{"prior":[],"prior":[]}',
            " " * (16 * 1024) + json.dumps(request()),
            json.dumps(request()).replace('"alpha": 1', '"alpha": 1, "alpha": 1'),
        ):
            with self.assertRaises(ValueError):
                licorne.general_truth_calibrate_v1(raw)

    def test_only_named_records(self) -> None:
        for path in (
            (),
            ("group", 0),
            ("group", 0, "evidence"),
            ("prior", 0),
            ("prior", 0, "stages", 0),
        ):
            data = request()
            if path:
                parent = data
                for field in path[:-1]:
                    parent = parent[field]
                parent[path[-1]] = list(parent[path[-1]].values())
            else:
                data = list(data.values())
            with self.assertRaises(ValueError):
                licorne.general_truth_calibrate_v1(json.dumps(data))
        d = request()
        d["group"][1]["evidence"]["members"] = None
        with self.assertRaises(ValueError):
            fit(d)
        d = request()
        d["prior"][0]["stages"].pop()
        with self.assertRaises(ValueError):
            fit(d)
        d = request()
        d["group"][0]["evidence"]["members"] = 1.0
        with self.assertRaises(ValueError):
            fit(d)
        d = request()
        row = d["group"][0]
        row["evidence"].update(nonmembers=1, rejected=1)
        d["group"] = [row | {"source": i % 16, "epoch": i // 16} for i in range(64)]
        raw = json.dumps(d, separators=(",", ":"))
        self.assertLess(len(raw), 16 * 1024)
        with self.assertRaises(ValueError):
            licorne.general_truth_calibrate_v1(raw)
