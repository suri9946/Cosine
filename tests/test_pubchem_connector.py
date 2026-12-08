"""Unit tests for PubChem PUG REST & PUG-View connector."""

import unittest
from unittest.mock import patch

import requests

from agents.retrieval.pubchem_connector import (
    _lookup_compound_cached,
    extract_toxicity_contexts,
    lookup_compound,
    pubchem_to_source_records,
)


class PubChemConnectorTests(unittest.TestCase):
    def setUp(self):
        _lookup_compound_cached.cache_clear()

    def test_lookup_compound_success_and_source_records(self):
        def fake_json(url: str):
            if "/cids/JSON" in url:
                return {"IdentifierList": {"CID": [2244]}}
            if "/property/" in url:
                return {
                    "PropertyTable": {
                        "Properties": [{
                            "MolecularFormula": "C9H8O4",
                            "MolecularWeight": "180.16",
                            "IUPACName": "2-acetyloxybenzoic acid",
                            "CanonicalSMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
                            "XLogP": 1.2,
                            "TPSA": 63.6,
                        }]
                    }
                }
            if "/synonyms/JSON" in url:
                return {"InformationList": {"Information": [{"Synonym": ["aspirin", "acetylsalicylic acid"]}]}}
            if "Pharmacology+and+Biochemistry" in url:
                return {"Record": {"StringWithMarkup": [{"String": "Inhibits COX-1 and COX-2."}]}}
            return {}

        with patch("agents.retrieval.pubchem_connector._get_json", side_effect=fake_json), \
             patch("agents.retrieval.pubchem_connector._get_bytes", return_value=b"PNGDATA"):
            data = lookup_compound("aspirin")
            self.assertTrue(data["found"])
            self.assertEqual(data["cid"], 2244)
            self.assertEqual(data["molecular_formula"], "C9H8O4")
            self.assertIsNotNone(data["structure_png_b64"])
            records = pubchem_to_source_records(data)
            self.assertGreaterEqual(len(records), 2)
            self.assertEqual(records[0].provider, "pubchem")
            self.assertEqual(records[0].pubchem_cid, 2244)

    def test_lookup_compound_not_found(self):
        with patch("agents.retrieval.pubchem_connector._get_json", return_value=None), \
             patch("agents.retrieval.pubchem_connector._get_bytes", return_value=None):
            data = lookup_compound("unknowncompoundxyz")
            self.assertFalse(data["found"])
            self.assertIsNone(data["cid"])
            self.assertEqual(data["status"], "NOT_FOUND")
            self.assertEqual(pubchem_to_source_records(data), [])

    def test_malformed_identity_payload_is_an_error_not_not_found(self):
        with patch("agents.retrieval.pubchem_connector._get_json", return_value={}):
            data = lookup_compound("aspirin")
        self.assertFalse(data["found"])
        self.assertEqual(data["status"], "ERROR")

    def test_provider_timeout_is_reported_separately_from_not_found(self):
        with patch("agents.retrieval.pubchem_connector._get_json", side_effect=requests.Timeout()):
            data = lookup_compound("aspirin")
        self.assertFalse(data["found"])
        self.assertEqual(data["status"], "TIMEOUT")

    def test_hazard_notes_are_deduplicated_and_do_not_create_study_conditions(self):
        data = {
            "found": True,
            "cid": 2244,
            "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244",
            "safety_notes": [
                "H302 (95.6%): Harmful if swallowed [Warning Acute toxicity, oral]",
                "H315 (20.6%): Causes skin irritation [Warning Skin corrosion/irritation]",
                "H302 (95.6%): Harmful if swallowed [Warning Acute toxicity, oral]",
            ],
        }
        contexts = extract_toxicity_contexts("aspirin", data)
        self.assertEqual(len(contexts), 2)
        self.assertTrue(all(item.context_type == "REGULATORY_HAZARD" for item in contexts))
        self.assertTrue(all(item.dose == "Not specified" for item in contexts))
        self.assertTrue(all(item.species == "Not specified" for item in contexts))
        self.assertTrue(all(item.endpoint == "Not specified" for item in contexts))


if __name__ == "__main__":
    unittest.main()
