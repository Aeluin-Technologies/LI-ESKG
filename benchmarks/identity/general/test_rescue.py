"""Exhaustive fences for the R1 bit sets, seed namespace and rescue cost."""

import unittest
from itertools import combinations

from .rescue import calibrate, names, offers
from .simulation import Row, generate


class Rescue(unittest.TestCase):
    def test_isolation(self):
        for split in ("rescue_train", "rescue_test"):
            with self.assertRaises(ValueError):
                generate(1, 0, "exact", split)
            with self.assertRaises(ValueError):
                generate(1, 100, "panel", split)
        with self.assertRaises(ValueError):
            calibrate(generate(8, 0, "panel", "rescue_test"))
        self.assertNotEqual(
            generate(8, 0, "panel", "rescue_train"),
            generate(8, 0, "panel", "rescue_test"),
        )

    def test_direct_oracle(self):
        rows = tuple(
            Row(str(i), i % 2, 0, x)
            for i, x in enumerate(
                ((0, 1, 2), (1, 2, 3), (None, 2, 1), (3, None, 1), (0, 0, 0))
            )
        )
        for k in (1, 14, 15, 16):
            for fallback in (True, False):
                for i, (base, rescued, allowed, fields) in enumerate(
                    offers(rows, k, fallback)
                ):
                    for j in range(len(rows)):
                        x, y = rows[i], rows[j]
                        same = x.source == y.source
                        admissible = same if k == 14 else k == 15 or not same
                        match = any(
                            a is not None and a == b
                            for a, b in zip(x.fields, y.fields, strict=True)
                        )
                        self.assertEqual(bool(allowed & (1 << j)), j > i and admissible)
                        self.assertEqual(bool(base & (1 << j)), j > i and match)
                        self.assertEqual(
                            bool(rescued & (1 << j)),
                            j > i
                            and (fallback or match or None in x.fields + y.fields),
                        )
                        self.assertEqual(base, fields[0] | fields[1] | fields[2])
        grid = rows * 173
        self.assertEqual(len(list(offers(grid[:864], 1, False))), 864)
        for bad in ((), grid):
            with self.assertRaises(ValueError):
                list(offers(bad, 1, False))

    def test_oversized_projection(self):
        from retrieval import Row as Listing

        from .rescue import indexed

        for row in (
            Listing("a" * 513, "", ()),
            Listing("a", "", ("",)),
            Listing("a", "", ("v",) * 513),
        ):
            with self.assertRaises(ValueError):
                indexed((row, row), "boundary")

    def test_incident_missing(self):
        for missing in (set(), {0}, {2, 3}, set(range(5))):
            edges = {(0, 2), (0, 1)}
            expected = edges | {
                (i, j)
                for i, j in combinations(range(5), 2)
                if i in missing or j in missing
            }
            masks = list(names(5, edges, missing))
            self.assertEqual(
                {(i, j) for i, m in enumerate(masks) for j in range(5) if (m >> j) & 1},
                expected,
            )
        for edges in ({(0, 0)}, {(2, 1)}, {(0, 5)}):
            with self.assertRaises(ValueError):
                list(names(5, edges, set()))
