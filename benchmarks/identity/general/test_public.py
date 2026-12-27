"""Public data admission and separation checks."""

import io
import unittest
from zipfile import ZipFile

from general.sources import archive, fetch


class Acquisition(unittest.TestCase):
    def test_denies_unknown_origin_before_io(self):
        with self.assertRaises(ValueError):
            fetch("https://example.invalid/records.zip")

    def test_zip_admission(self):
        for name in ("../x.csv", "x/y.csv/../z.csv", "x\\y.csv", "/x.csv"):
            stream = io.BytesIO()
            with ZipFile(stream, "w") as data:
                data.writestr(name, "id,title\n")
            with self.assertRaises(ValueError):
                archive(stream.getvalue())

    def test_exact_members(self):
        stream = io.BytesIO()
        with ZipFile(stream, "w") as data:
            data.writestr("a.csv", "id,title\n")
        with self.assertRaises(ValueError):
            archive(stream.getvalue(), {"b.csv"})


class Split(unittest.TestCase):
    def test_components(self):
        from general.sources import Population, Row
        from general.splits import split_by_component

        rows = tuple(Row(i, i % 2, ("foo", "bar")) for i in range(60))
        data = Population(rows, frozenset({(1, 2), (2, 3)}), "cross_source", "test")
        train, test = split_by_component(data)
        a, b = ({row.key for row in sample.records} for sample in (train, test))
        self.assertTrue(a.isdisjoint(b))
        self.assertTrue({1, 2, 3} <= a or {1, 2, 3} <= b)
        with self.assertRaises(ValueError):
            Population(rows, frozenset({(1, 3)}), "cross_source", "test")

    def test_blocked(self):
        from general.sources import Population, Row
        from general.splits import split_by_component

        rows = tuple(Row(i, i % 2, ("foo", "bar")) for i in range(10))
        data = Population(
            rows,
            frozenset({(0, 1), (1, 2), (4, 5)}),
            "listed_pairs",
            "test",
            (
                frozenset({(1, 2), (2, 3), (4, 5)}),
                frozenset({(6, 7)}),
                frozenset({(0, 1), (8, 9)}),
            ),
        )
        train, test = split_by_component(data)
        self.assertEqual({row.key for row in train.records}, {4, 5})
        self.assertEqual({row.key for row in test.records}, {0, 1, 8, 9})


class Projection(unittest.TestCase):
    def test_dictionary(self):
        from general.projection import design
        from general.sources import Row

        records = tuple(
            Row(i, i % 2, ("small" if i % 2 else "larger", "venue"), str(i % 2))
            for i in range(40)
        )
        projection, stats = design(records, (Row(1, 1, ("never seen", "z"), "new"),))
        self.assertNotIn("never seen", str(projection["states"]))
        self.assertEqual(stats["unrepresented"][0], 1)
        self.assertEqual(
            projection["observations"]["rows"][0]["fields"][0], {"Text": "never seen"}
        )


class Comparators(unittest.TestCase):
    def test_control(self):
        from general.public import structured
        from general.sources import Population, Row

        records = tuple(
            Row(i, 0, (x, "location")) for i, x in enumerate(["first", "first", "last"])
        )
        train = Population(records, frozenset({(0, 1)}), "all_pairs", "fixture")
        p, q = structured(train, records, train.pairs(), 1 / 3)
        self.assertEqual(len(p), 3)
        self.assertGreater(p[0], p[1])
        for a, b in zip(p, q, strict=True):
            self.assertAlmostEqual(a + b, 1.0)


class Pinned(unittest.TestCase):
    def test_conflicting_annotation(self):
        from unittest.mock import patch

        from general.sources import load_public

        x = b"id,name,description,price\na,A,,\n"
        y = b"id,name,description,manufacturer,price\nb,B,,,\n"
        split = b"id1,id2,label\na,b,true\na,b,false\n"
        with (
            patch("general.sources._files", return_value=[x, y, split, split, split]),
            self.assertRaises(ValueError),
        ):
            load_public("mannheim-abt-buy")

    def test_duplicate_identifier(self):
        from unittest.mock import patch

        from general.sources import load_public

        x = b"id,name,description,price\na,A,,\na,B,,\n"
        with (
            patch("general.sources._files", return_value=[x, x, b"id1,id2\na,b\n"]),
            self.assertRaises(ValueError),
        ):
            load_public("abt-buy")

    def test_digest_drift(self):
        from unittest.mock import patch

        from general.sources import _raw

        with (
            patch("general.sources.fetch", return_value=b"not an archive"),
            self.assertRaises(ValueError),
        ):
            _raw("abt-buy")

    def test_no_follow_redirect(self):
        from unittest.mock import patch

        from general.sources import RESOURCES

        with patch("general.sources.HTTPSConnection") as factory:
            connection = factory.return_value
            connection.getresponse.return_value.status = 302
            with self.assertRaises(OSError):
                fetch(RESOURCES["abt-buy"])
            self.assertEqual(connection.request.call_count, 1)
            connection.close.assert_called_once()

    def test_oversized(self):
        from general.sources import LIMIT

        with self.assertRaises(ValueError):
            archive(bytes(LIMIT + 1))

    def test_static(self):
        from general.sources import _record

        row = _record(0, 0, {"name": "Sample", "price": "$12.04", "id": "supplier ID"})
        self.assertEqual(row.text, ("sample", None))
        self.assertEqual(row.numeric, 1204)
        self.assertIsNone(row.time)


class Mannheim(unittest.TestCase):
    def test_conflict_component(self):
        from general.sources import _quarantine

        labels = {
            (0, 2): {True, False},
            (1, 2): {True},
            (0, 3): {False},
            (4, 5): {True},
        }
        self.assertEqual(_quarantine(labels), {0, 1, 2})

    def test_colliding_keys(self):
        from unittest.mock import patch

        from general.sources import load_public

        x = b"id,title,authors,venue,year\nAB,A,,,\nab,B,,,\n"
        with (
            patch("general.sources._files", return_value=[x, x, b"id1,id2\na,b\n"]),
            self.assertRaises(ValueError),
        ):
            load_public("mannheim-dblp-scholar")


class ScientificScope(unittest.TestCase):
    def test_partial_and_nonclosed_groups_are_rejected(self):
        from general.projection import fit
        from general.sources import Population, Row
        from general.splits import UnverifiedGroups

        rows = tuple(Row(i, i % 2, ("item", "vendor")) for i in range(4))
        edges = frozenset({(0, 1), (1, 2), (2, 3)})
        for data in (
            Population(rows, edges, "cross_source", "test"),
            Population(rows, frozenset(), "listed_pairs", "test", (edges,)),
        ):
            with self.assertRaises(UnverifiedGroups):
                fit(data, rows)

    def test_design_and_diagnostics_are_independent(self):
        from general.public import panel_checks

        scores = {
            k: {"slope": 1, "ece": 0.01} for k in ("v1", "v2", "splink", "prevalence")
        }
        intervals = {
            k: {m: {"interval": [0, 1]} for m in ("log_loss", "brier")} for k in scores
        }
        for status, unmonitored, diagnostic, coverage in [
            ("passed", 28, True, False),
            ("indeterminate", 0, False, True),
            ("passed", 0, True, True),
        ]:
            details = {
                k: {"diagnostics": {"status": status, "unmonitored": unmonitored}}
                for k in ("v1", "v2")
            }
            checks = panel_checks(True, 30, 30, 30, scores, intervals, details)
            self.assertTrue(checks["design"])
            self.assertEqual(checks["monitored_passed"], diagnostic)
            self.assertEqual(checks["all_queries_monitored"], coverage)
            self.assertEqual(all(checks.values()), diagnostic and coverage)
            self.assertFalse(
                panel_checks(False, 30, 30, 30, scores, intervals, details)["design"]
            )
            self.assertFalse(
                panel_checks(True, 30, 29, 30, scores, intervals, details)["design"]
            )

    def test_empty_official_fold_is_reported(self):
        from general.sources import Population, Row
        from general.splits import InsufficientFrame, split_by_component

        rows = tuple(Row(i, i % 2, ("item", "vendor")) for i in range(4))
        edges = frozenset({(0, 1), (1, 2)})
        with self.assertRaises(InsufficientFrame):
            split_by_component(
                Population(
                    rows,
                    edges,
                    "listed_pairs",
                    "test",
                    (frozenset({(0, 1)}), frozenset(), frozenset({(1, 2)})),
                )
            )


class WorkerShape(unittest.TestCase):
    def test_guest_requires_exact_linux_ram_map(self):
        from general.scale import guest_ram

        shape = "00001000-0009fbff : System RAM\n00100000-bfffffff : System RAM\n100000000-83fffffff : System RAM\n"
        self.assertEqual(guest_ram(shape), 32 << 30)
        self.assertEqual(guest_ram(shape.replace("83fffffff", "87fffffff")), 33 << 30)
        for altered in (
            "",
            "00000000-00000000 : System RAM",
            shape + shape,
            shape.replace("00100000", "00110000"),
        ):
            self.assertIsNone(guest_ram(altered))
