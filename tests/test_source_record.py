"""Unit tests for normalized SourceRecord data contract."""

import unittest
from agents.retrieval.source_record import SourceRecord, make_source_record


class SourceRecordTests(unittest.TestCase):
    def test_make_source_record_populates_hash_and_timestamp(self):
        rec = make_source_record(
            provider="PubChem",
            source_url="https://pubchem.ncbi.nlm.nih.gov/compound/2244",
            title="Aspirin Summary",
            content="Molecular formula   C9H8O4.",
            compound_name="aspirin",
            pubchem_cid=2244,
        )
        self.assertIsInstance(rec, SourceRecord)
        self.assertEqual(rec.provider, "pubchem")
        self.assertEqual(rec.content, "Molecular formula C9H8O4.")
        self.assertEqual(len(rec.content_hash), 64)
        self.assertTrue(rec.retrieved_at)


if __name__ == "__main__":
    unittest.main()
