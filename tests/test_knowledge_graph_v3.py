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
        self.assertFalse(any("fluorinated_analog_of" in p for p in paths))

    def test_triflusal_aspirin_relationship_uses_source_supported_specific_label(self):
        kg = KnowledgeGraphEngine(load_seed=True)
        triflusal = kg._node_id("compound", "triflusal")
        aspirin = kg._node_id("compound", "aspirin")
        edges = kg.graph.get_edge_data(triflusal, aspirin)
        self.assertIsNotNone(edges)
        relationship = next(iter(edges.values()))
        self.assertEqual(relationship["relation"], "structurally_similar_to")
        self.assertEqual(relationship["source_id"], "PMID:226020")
        self.assertEqual(relationship["source_url"], "https://pubmed.ncbi.nlm.nih.gov/226020/")
        self.assertEqual(relationship["verification_status"], "verified")
        self.assertIn("structurally similar", relationship["evidence_passage"])
        self.assertNotIn("fluorinated_analog_of", {edge["relation"] for edge in edges.values()})

    def test_aspirin_mechanism_seed_uses_scientific_sources(self):
        kg = KnowledgeGraphEngine(load_seed=True)
        aspirin = kg._node_id("compound", "aspirin")
        relations = {
            (data["relation"], data["object"]): data
            for _, _, data in kg.graph.out_edges(aspirin, data=True)
        }
        cox1 = relations[("acetylates", "cox-1")]
        cox2 = relations[("acetylates", "cox-2")]
        self.assertEqual(cox1["source_id"], "PMID:24942808")
        self.assertEqual(cox2["source_id"], "PMID:8175750")
        self.assertTrue(cox1["source_url"].startswith("https://pubmed.ncbi.nlm.nih.gov/"))
        self.assertTrue(cox2["source_url"].startswith("https://pubmed.ncbi.nlm.nih.gov/"))

    def test_unverified_graph_edges_cannot_create_fallback_paths(self):
        kg = KnowledgeGraphEngine(load_seed=False)
        kg.add_edge_provenance(GraphEdge(
            subject="triflusal", subject_type="compound", relation="fluorinated_analog_of",
            object="aspirin", object_type="compound", source_id="PubChem CID 9458",
            source_url="https://pubchem.ncbi.nlm.nih.gov/compound/9458",
            evidence_passage="", evidence_type="curated_structural", verification_status="unverified",
        ))
        queries, paths, edges = kg.discover_fallback_queries(
            ["aspirin"], proposed_modification="fluorine", max_queries=4,
        )
        self.assertNotIn("fluorinated_analog_of", " ".join(" ".join(path) for path in paths))
        self.assertFalse(any(edge.relation == "fluorinated_analog_of" for edge in edges))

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
