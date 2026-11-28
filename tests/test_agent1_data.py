"""Data contract and provenance tests for COSIN v2.0 live retrieval."""

import unittest

from agents.retrieval.source_record import make_source_record
from agents.retrieval.pubchem_connector import pubchem_to_source_records
from agents.retrieval.dailymed_connector import dailymed_to_source_records


class Agent1DataTests(unittest.TestCase):
    def test_source_record_preserves_sha256_and_provenance(self):
        rec = make_source_record(
            provider="pubchem",
            source_url="https://pubchem.ncbi.nlm.nih.gov/compound/2244",
            title="Aspirin",
            content="Molecular formula C9H8O4.",
            compound_name="aspirin",
            pubchem_cid=2244,
        )
        self.assertEqual(len(rec.content_hash), 64)
        self.assertEqual(rec.pubchem_cid, 2244)
        self.assertTrue(rec.retrieved_at)

    def test_pubchem_and_dailymed_converters_preserve_attribution(self):
        pubchem_recs = pubchem_to_source_records({
            "found": True,
            "compound_name": "aspirin",
            "cid": 2244,
            "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244",
            "molecular_formula": "C9H8O4",
            "molecular_weight": 180.16,
            "iupac_name": "2-acetyloxybenzoic acid",
            "canonical_smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
            "pharmacology_notes": ["COX inhibitor"],
            "safety_notes": [],
        })
        self.assertEqual(len(pubchem_recs), 2)
        self.assertEqual(pubchem_recs[0].provider, "pubchem")

        dm_avail = dailymed_to_source_records({
            "label_status": "AVAILABLE",
            "drug_name": "aspirin",
            "setid": "set-123",
            "title": "ASPIRIN",
            "source_url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=set-123",
            "sections": {"INDICATIONS AND USAGE": "Pain relief."},
        })
        self.assertEqual(len(dm_avail), 1)
        self.assertEqual(dm_avail[0].spl_setid, "set-123")

        dm_unavail = dailymed_to_source_records({
            "label_status": "UNAVAILABLE",
            "drug_name": "unknown-drug",
        })
        self.assertEqual(dm_unavail, [])


if __name__ == "__main__":
    unittest.main()
