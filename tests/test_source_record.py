"""Unit tests for normalized SourceRecord data contract."""

import unittest
from agents.retrieval.source_record import (
    SourceRecord, canonical_evidence_dict, evidence_reference_from_dict, make_source_record,
)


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

    def test_canonical_evidence_round_trip_preserves_run_and_source_identity(self):
        rec = make_source_record(
            provider="PubMed", source_url="https://pubmed.example/1", title="A study",
            content="Measured endpoint passage.", compound_name="aspirin", run_id="run-1",
            pmid="123", doi="10.1/example", study_type="experimental",
        )
        canonical = canonical_evidence_dict(rec, retrieval_agent="agent1")
        restored = evidence_reference_from_dict(canonical)
        self.assertEqual(restored.evidence_id, rec.record_id)
        self.assertEqual(restored.run_id, "run-1")
        self.assertEqual(restored.source_identifiers["pmid"], "123")
        self.assertEqual(restored.text, "Measured endpoint passage.")

    def test_source_text_integrity_metadata_records_original_and_retained_sections(self):
        rec = make_source_record(
            provider="PubMed", source_url="https://pubmed.example/2", title="A study",
            content="<h4>Results</h4>" + ("Aspirin reduced inflammation. " * 80)
                    + "<h4>Conclusions</h4>Finding retained.",
            compound_name="aspirin", max_content_chars=120,
        )
        metadata = rec.metadata
        self.assertGreater(metadata["original_available_text_length"], metadata["stored_text_length"])
        self.assertTrue(metadata["source_text_truncated"])
        self.assertEqual(metadata["source_sections_available"], ["RESULTS", "CONCLUSIONS"])
        self.assertEqual(metadata["stored_sections_retained"], ["RESULTS"])


if __name__ == "__main__":
    unittest.main()
