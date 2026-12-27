"""Synthetic contract probes. No labels or corpus readers."""

from itertools import combinations, permutations
from unittest import TestCase

from candidates import STRATEGIES, Buyer, compare, generate


def buyer(key: int, name: str) -> Buyer:
    return Buyer(key, name, "", "", "", "")


class RetrievalTests(TestCase):
    def test_multiple_rules_one_pair_and_disjoint_text(self) -> None:
        rows = (
            Buyer(6, "county xyz", "road", "town", "abc", "aa"),
            Buyer(2, "county xyz", "road", "town", "abc", "bb"),
            buyer(0, "wxyz"),
            buyer(9, "a"),
            buyer(5, "a"),
        )
        panels = generate(rows, 10)
        self.assertEqual(tuple(p.strategy for p in panels), STRATEGIES)
        exact, multi, text, union, full = panels
        self.assertEqual(exact.pairs, ((2, 6), (5, 9)))
        self.assertEqual(multi.pairs, exact.pairs)
        self.assertEqual(len(multi.rules[0]), 4)
        self.assertEqual(text.pairs, ((0, 2), (0, 6), (2, 6)))
        self.assertEqual(union.pairs, (*text.pairs, (5, 9)))
        self.assertEqual(len(union.rules[2]), 5)
        self.assertEqual(full.pairs, tuple(combinations([0, 2, 5, 6, 9], 2)))
        for panel in panels:
            self.assertGreater(panel.elapsed_ns, 0)
            for pair, rules in zip(panel.pairs, panel.rules, strict=True):
                self.assertLess(*pair)
                self.assertTrue(rules)
                self.assertEqual(tuple(sorted(set(rules))), rules)

    def test_empty_fields_and_token_sets(self) -> None:
        rows = (buyer(0, ""), buyer(1, ""), buyer(2, "à à b"), buyer(3, "à c"))
        for panel in generate(rows, 6)[:-1]:
            self.assertNotIn((0, 1), panel.pairs)
        scores = compare(rows, 6)
        self.assertEqual(tuple(scores), tuple(combinations(range(4), 2)))
        self.assertEqual(scores[0, 1], (0.0, 0.0, False, False, False))
        self.assertAlmostEqual(scores[2, 3][1], 1 / 3)

    def test_every_permutation_preserves_identity_and_ignores_country(
        self,
    ) -> None:
        rows = (
            Buyer(7, "umé", "a", "b", "c", "one"),
            Buyer(4, "umé", "a", "b", "c", "two"),
            buyer(3, "b"),
        )
        scores = compare(rows, 3)
        self.assertEqual(scores[4, 7], (1.0, 1.0, True, True, True))
        expected = generate(rows, 3)
        for perm in permutations(rows):
            self.assertEqual(compare(perm, 3), scores)
            for p, q in zip(generate(perm, 3), expected, strict=True):
                self.assertEqual((p.pairs, p.rules), (q.pairs, q.rules))

    def test_fail_closed_before_producing_partial_results(self) -> None:
        for rows, budget in (
            ((buyer(1, "x"), buyer(1, "y")), 1),
            ((buyer(1, "x"), buyer(2, "y")), 0),
            ((buyer(1, "x" * 513),), 0),
            ((buyer(1, "bad  key"),), 0),
            ((buyer(-1, "x"),), 0),
            (tuple(buyer(i, "") for i in range(1001)), 499500),
        ):
            with self.assertRaises(ValueError):
                generate(rows, budget)
            with self.assertRaises(ValueError):
                compare(rows, budget)

    def test_selective_comparison_charges_only_requested_pairs(self) -> None:
        rows = (buyer(1, "abc"), buyer(2, "ab"), buyer(3, "d"))
        self.assertEqual(compare(rows, 0, ()), {})
        full = compare(rows, 3)
        self.assertEqual(compare(rows, 1, ((1, 2),)), {(1, 2): full[1, 2]})
        for invalid in (((2, 1),), ((1, 4),), ((1, 1),), ((1, 2), (1, 2))):
            with self.assertRaises(ValueError):
                compare(rows, 3, invalid)

    def test_unicode_trigrams_and_all_selective_features(self) -> None:
        rows = tuple(
            buyer(i, name)
            for i, name in enumerate(
                ("", "", "東京", "東京", "東京市", "東京市立")
            )
        )
        panels = generate(rows, 15)
        self.assertEqual(panels[2].pairs, ((4, 5),))
        expected = compare(rows, 15)
        for panel in panels:
            self.assertEqual(
                compare(rows, len(panel.pairs), panel.pairs),
                {key: expected[key] for key in panel.pairs},
            )
