"""Unit tests for NetworkX KnowledgeGraphEngine provenance and fallback discovery."""

import unittest

from agents.knowledge_graph import KnowledgeGraphEngine
from agents.retrieval.source_record import GraphEdge, make_source_record


class KnowledgeGraphV3Tests(unittest.TestCase):
    def test_edge_without_provenance_is_rejected(self):
        kg = KnowledgeGraphEngine(load_seed=False)
        with self.assertRaises(ValueError):
            kg.add_edge_provenance(
                GraphEdge(
                    subject="aspirin",
                    subject_type="compound",
                    relation="inhibits",
                    object="cox-1",
                    object_type="enzyme",
                    source_id="",
                    source_url="",
                )
            )

    def test_shared_target_and_fallback_queries_for_comparison(self):
        kg = KnowledgeGraphEngine(load_seed=True)
        queries, paths, edges = kg.discover_fallback_queries(["aspirin", "triflusal"], max_queries=4)
        self.assertGreaterEqual(len(queries), 1)
        self.assertTrue(any("shared_target" in p for p in paths))
        self.assertGreaterEqual(len(edges), 1)

    def test_publication_ingestion_marks_mentions_unverified_not_causal(self):
        kg = KnowledgeGraphEngine(load_seed=False)
        rec = make_source_record(
            provider="pubmed",
            source_url="https://pubmed.ncbi.nlm.nih.gov/999999/",
            title="Aspirin and COX-2 study",
            content="Aspirin was studied alongside COX-2 and NF-kB in vitro.",
            compound_name="aspirin",
            pmid="999999",
        )
        added = kg.ingest_source_records([rec], ["aspirin"])
        self.assertGreaterEqual(added, 2)
        data = kg.to_dict()
        mention_edges = [e for e in data["edges"] if e["relation"] == "mentions_entity"]
        self.assertTrue(all(e["verification_status"] == "unverified" for e in mention_edges))


if __name__ == "__main__":
    unittest.main()
