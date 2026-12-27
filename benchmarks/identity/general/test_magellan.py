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

    def test_feature_pairs_without_foreign_keys(self):
        from .magellan import listed

        result = listed(
            b"id,label,left_title,right_title\n100,1,Rain,Rain\n101,0,Rain,Snow\n"
        )
        self.assertEqual(result["positive"], 1)
        self.assertEqual(result["conditional_hits"], 1)
        self.assertNotIn("reduction", result)

    def test_published_key_aliases(self):
        tables = {
            "tableA": b"id,title,author\n0,A,B\n",
            "tableB": b"id,title,author\n0,B,C\n",
            "test": b"_id,label,table1.id,table2.id,table1.title,table2.title\n1,0,0,0,A,B\n",
        }
        _, labels = panel(tables)
        self.assertEqual(labels, {(0, 1): False})
