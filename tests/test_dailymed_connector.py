"""Unit tests for DailyMed connector covering both AVAILABLE and UNAVAILABLE labels."""

import unittest
from unittest.mock import MagicMock, patch

import requests

from agents.retrieval.dailymed_connector import dailymed_to_source_records, get_drug_label


class DailyMedConnectorTests(unittest.TestCase):
    def test_valid_label_retrieved_with_attribution(self):
        search_resp = MagicMock(status_code=200, ok=True)
        search_resp.json.return_value = {
            "data": [{"setid": "186a6270-test", "title": "ASPIRIN TABLET", "published_date": "2026-01-01"}]
        }
        detail_resp = MagicMock(status_code=200, ok=True)
        detail_resp.json.return_value = {
            "data": {
                "sections": [
                    {"title": "INDICATIONS AND USAGE", "text": "<p>Temporary relief of minor aches and pains.</p>"},
                    {"title": "WARNINGS", "text": "<p>Reye's syndrome warning.</p>"},
                ]
            }
        }
        with patch("agents.retrieval.dailymed_connector.requests.get", side_effect=[search_resp, detail_resp]):
            res = get_drug_label("aspirin")
            self.assertEqual(res["label_status"], "AVAILABLE")
            self.assertEqual(res["setid"], "186a6270-test")
            self.assertIn("186a6270-test", res["source_url"])
            records = dailymed_to_source_records(res)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0].spl_setid, "186a6270-test")

    def test_empty_label_search_is_distinguished_from_provider_failure(self):
        empty_resp = MagicMock(status_code=200, ok=True)
        empty_resp.json.return_value = {"data": []}
        with patch("agents.retrieval.dailymed_connector.requests.get", return_value=empty_resp):
            res = get_drug_label("novel-experimental-compound-99")
            self.assertEqual(res["label_status"], "EMPTY_RESULTS")
            self.assertIsNone(res["setid"])
            self.assertEqual(dailymed_to_source_records(res), [])

    def test_malformed_search_payload_is_reported_as_error(self):
        malformed_resp = MagicMock(status_code=200, ok=True)
        malformed_resp.json.return_value = {}
        with patch("agents.retrieval.dailymed_connector.requests.get", return_value=malformed_resp):
            res = get_drug_label("aspirin")
        self.assertEqual(res["label_status"], "ERROR")

    def test_search_timeout_is_reported_separately(self):
        with patch("agents.retrieval.dailymed_connector.requests.get", side_effect=requests.Timeout()):
            res = get_drug_label("aspirin")
        self.assertEqual(res["label_status"], "TIMEOUT")


if __name__ == "__main__":
    unittest.main()
