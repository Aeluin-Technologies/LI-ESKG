"""Protocol M1 and M4 invariants without access to any real data."""

import unittest
from dataclasses import replace
from math import fsum

from .simulation import generate, projection, recovery, v1


class Simulations(unittest.TestCase):
    def test_population(self) -> None:
        for i in range(1, 17):
            pop = generate(i, 0)
            self.assertEqual(len(pop.rows), 6 if i == 16 else 8)
            self.assertEqual(pop, generate(i, 0))
            self.assertEqual(len(set(pop.gold)), 4)
            self.assertEqual(len({r.key for r in pop.rows}), len(pop.rows))
            self.assertNotEqual(pop.rows, generate(i, 0, "exact", "train").rows)
            self.assertEqual(
                len(generate(i, 1, "panel").rows), {15: 560, 16: 384}.get(i, 512)
            )
            output = projection(pop)
            self.assertEqual(output, projection(replace(pop, gold=(), truth=())))
            self.assertEqual(len(output["states"]), 64)
            self.assertAlmostEqual(fsum(output["scenarios"][0]["prior"]), 1)
            self.assertEqual(v1(pop)["fields"][0]["levels"], 64 if i == 4 else 4)
        with self.assertRaises(ValueError):
            generate(1, 100)

    def test_correlated_controls(self) -> None:
        prior = projection(generate(2, 0))["scenarios"][0]["prior"]
        self.assertAlmostEqual(
            fsum(v for index, v in enumerate(prior) if index // 16 == (index // 4) % 4),
            0.925,
        )
        for k in (5, 6):
            self.assertEqual(
                v1(generate(k, 1))["fields"][0]["redraw_ppm"], [192500] * 2
            )
        pop = generate(10, 0)
        self.assertNotEqual(projection(pop, mnar=0.1), projection(pop))
        with self.assertRaises(ValueError):
            projection(pop, mnar=1.1)

    def test_audit_contract(self) -> None:
        score = recovery()
        self.assertEqual(score["replicates"], 100)
        self.assertEqual(len(score["contrasts"]), 3)
        for contrast in score["contrasts"].values():
            self.assertTrue(0 <= contrast["coverage"] <= 1)
            self.assertGreaterEqual(contrast["standardized_bias"], 0)

    def test_partial_pooling_and_empty_source(self) -> None:
        from random import Random

        from .channel_audit import pool

        posterior = pool(((0, 0), (10, 100)), (0.05, 0.2))
        self.assertAlmostEqual(sum(posterior.weights), 1)
        self.assertAlmostEqual(
            posterior.means()[0],
            sum(m * w for m, w in zip((0.05, 0.2), posterior.weights, strict=True)),
        )
        self.assertEqual(
            posterior.joint_draw(Random(1)), posterior.joint_draw(Random(1))
        )
        with self.assertRaises(ValueError):
            pool(((99, 80),), (0.1,))
        with self.assertRaises(ValueError):
            pool(((1, 1),), (0.1, 0.1))

    def test_transfer_design(self) -> None:
        for i in (7, 11):
            for split, value in (("transfer_train", 0), ("transfer_test", 1)):
                pop = generate(i, 2, "panel", split)
                self.assertEqual(
                    {row.source if i == 7 else row.time for row in pop.rows}, {value}
                )

    def test_identical_experiments_disagree_about_identity(self) -> None:
        from .simulation import aliasing, missingness

        experiment = aliasing()
        a, b = experiment["agreement"]
        self.assertAlmostEqual(a, b)
        self.assertNotEqual(*experiment["binder_merge_3_to_2"])
        low, high = missingness()
        for i, j in zip(low["observed"], high["observed"], strict=True):
            self.assertAlmostEqual(i, j)
        self.assertNotEqual(low["unit_cost_merge"], high["unit_cost_merge"])
