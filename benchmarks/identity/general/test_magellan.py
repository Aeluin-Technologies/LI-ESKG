"""Only supplied, unique, cross-table test edges carry labels."""

import unittest
from .magellan import panel


class TestMagellan(unittest.TestCase):
    def test_zero_and_invalid_identifiers(self):
        tables = {
            "tableA": b"id,title,author\n0,A,B\n",
            "tableB": b"id,title,author\n0,B,C\n",
        }
        facts = b"ltable_id,rtable_id,label\n0,0,1\n"
        rows, labels = panel(tables | {"test": facts})
        self.assertEqual(len(rows), 2)
        self.assertEqual(labels, {(0, 1): True})
        for payload in [
            facts + b"0,0,0\n",
            facts.replace(b"0,0,1", b"1,0,1"),
            facts.replace(b"0,0,1", b"0,0,2"),
        ]:
            with self.assertRaises(ValueError):
                panel(tables | {"test": payload})
