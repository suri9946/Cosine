"""NetworkX-backed, provenance-locked multi-drug Knowledge Graph for COSIN v3.0.

Supports source-backed relationships across compounds, genes, proteins, targets,
enzymes, receptors, pathways, diseases, metabolites, endpoints, and publications.
Paper co-occurrence is NEVER treated as a confirmed biological interaction.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import networkx as nx

from agents.retrieval.source_record import GraphEdge, SourceRecord

NODE_TYPES = {
    "compound", "gene", "protein", "target", "enzyme", "receptor",
    "pathway", "disease", "metabolite", "endpoint", "publication",
}

# Verified reference biological relationships with source-specific evidence URLs.
# Used only as a source-attributed seed for KG-guided query discovery.
_VERIFIED_BIO_SEED: list[dict[str, str]] = [
    {
        "subject": "aspirin", "subject_type": "compound",
        "relation": "acetylates", "object": "cox-1", "object_type": "enzyme",
        "source_id": "PMID:24942808", "source_url": "https://pubmed.ncbi.nlm.nih.gov/24942808/",
        "evidence_passage": "A phase I study in healthy subjects directly measured increased platelet COX-1 acetylation after enteric-coated aspirin.",
        "experimental_model": "Phase I study in healthy subjects", "species": "Human",
        "evidence_type": "direct_experimental", "verification_status": "verified",
    },
    {
        "subject": "aspirin", "subject_type": "compound",
        "relation": "acetylates", "object": "cox-2", "object_type": "enzyme",
        "source_id": "PMID:8175750", "source_url": "https://pubmed.ncbi.nlm.nih.gov/8175750/",
        "evidence_passage": "A study of human COX-2 found acetylation after incubation with aspirin; the treated enzyme retained oxygenase activity with altered product formation.",
        "experimental_model": "Human prostaglandin endoperoxide synthase-2 assay", "species": "Human",
        "evidence_type": "direct_experimental", "verification_status": "verified",
    },
    {
        "subject": "cox-2", "subject_type": "enzyme",
        "relation": "mediates", "object": "prostaglandin synthesis", "object_type": "pathway",
        "source_id": "PMID:9325293", "source_url": "https://pubmed.ncbi.nlm.nih.gov/9325293/",
        "evidence_passage": "Macrophage experiments describe COX-1 and COX-2 as initiating prostaglandin E2 synthesis and examine their distinct roles in cytokine production.",
        "experimental_model": "Peritoneal macrophage experiments", "species": "Mouse",
        "evidence_type": "direct_experimental", "verification_status": "verified",
    },
    {
        "subject": "prostaglandin synthesis", "subject_type": "pathway",
        "relation": "contributes_to", "object": "anti-inflammatory activity", "object_type": "endpoint",
        "source_id": "PMID:6416064", "source_url": "https://pubmed.ncbi.nlm.nih.gov/6416064/",
        "evidence_passage": "A review describes aspirin and other NSAIDs acting in part through cyclooxygenase inhibition and reduced prostaglandin synthesis, which can reduce inflammatory effects.",
        "experimental_model": "Mechanistic literature review", "species": "Not applicable",
        "evidence_type": "indirect_mechanistic", "verification_status": "verified",
    },
    {
        "subject": "triflusal", "subject_type": "compound",
        "relation": "inhibits", "object": "cox-1", "object_type": "enzyme",
        "source_id": "PMID:3128800", "source_url": "https://pubmed.ncbi.nlm.nih.gov/3128800/",
        "evidence_passage": "In vitro and ex vivo rat studies found that triflusal inhibits platelet cyclooxygenase and thromboxane production, with lower potency than aspirin.",
        "experimental_model": "In vitro and ex vivo platelet/enzyme assays", "species": "Rat",
        "evidence_type": "direct_experimental", "verification_status": "verified",
    },
    {
        "subject": "triflusal", "subject_type": "compound",
        "relation": "structurally_similar_to", "object": "aspirin", "object_type": "compound",
        "source_id": "PMID:226020", "source_url": "https://pubmed.ncbi.nlm.nih.gov/226020/",
        "evidence_passage": "A comparative study describes triflusal as structurally similar to acetylsalicylic acid and reports a different pharmacological profile.",
        "experimental_model": "Comparative pharmacology study", "species": "Multiple experimental systems",
        "evidence_type": "curated_structural", "verification_status": "verified",
    },
    {
        "subject": "triflusal", "subject_type": "compound",
        "relation": "modulates", "object": "nf-kb", "object_type": "pathway",
        "source_id": "PMID:10217529", "source_url": "https://pubmed.ncbi.nlm.nih.gov/10217529/",
        "evidence_passage": "Cell experiments in human endothelial cells and rat macrophages found that triflusal inhibited NF-kappaB activation and downstream inflammatory readouts.",
        "experimental_model": "Human endothelial cells and rat macrophages", "species": "Human / Rat",
        "evidence_type": "indirect_mechanistic", "verification_status": "verified",
    },
    {
        "subject": "ibuprofen", "subject_type": "compound",
        "relation": "inhibits", "object": "cox-1", "object_type": "enzyme",
        "source_id": "PubChem CID 3672", "source_url": "https://pubchem.ncbi.nlm.nih.gov/compound/3672",
        "evidence_passage": "Ibuprofen is a non-selective reversible inhibitor of COX-1 and COX-2.",
        "experimental_model": "Enzymatic & clinical studies", "species": "Human",
        "evidence_type": "direct_experimental", "verification_status": "verified",
    },
    {
        "subject": "ibuprofen", "subject_type": "compound",
        "relation": "inhibits", "object": "cox-2", "object_type": "enzyme",
        "source_id": "PubChem CID 3672", "source_url": "https://pubchem.ncbi.nlm.nih.gov/compound/3672",
        "evidence_passage": "Inhibition of COX-2 reduces prostaglandin synthesis at sites of inflammation.",
        "experimental_model": "Enzymatic & clinical studies", "species": "Human",
        "evidence_type": "direct_experimental", "verification_status": "verified",
    },
    {
        "subject": "paracetamol", "subject_type": "compound",
        "relation": "metabolized_to", "object": "napqi", "object_type": "metabolite",
        "source_id": "PubChem CID 1983", "source_url": "https://pubchem.ncbi.nlm.nih.gov/compound/1983",
        "evidence_passage": "CYP2E1 oxidizes paracetamol to the reactive metabolite NAPQI, detoxified by glutathione.",
        "experimental_model": "Hepatic microsome & clinical toxicology", "species": "Human / Rodent",
        "evidence_type": "direct_experimental", "verification_status": "verified",
    },
    {
        "subject": "paracetamol", "subject_type": "compound",
        "relation": "substrate_of", "object": "cyp2e1", "object_type": "enzyme",
        "source_id": "PubChem CID 1983", "source_url": "https://pubchem.ncbi.nlm.nih.gov/compound/1983",
        "evidence_passage": "CYP2E1 mediates oxidative bioactivation of acetaminophen in overdose.",
        "experimental_model": "Hepatic metabolism assays", "species": "Human",
        "evidence_type": "direct_experimental", "verification_status": "verified",
    },
    {
        "subject": "metformin", "subject_type": "compound",
        "relation": "activates", "object": "ampk", "object_type": "pathway",
        "source_id": "PubChem CID 4091", "source_url": "https://pubchem.ncbi.nlm.nih.gov/compound/4091",
        "evidence_passage": "Metformin activates AMP-activated protein kinase (AMPK), suppressing hepatic gluconeogenesis.",
        "experimental_model": "Hepatocyte & clinical studies", "species": "Human / Rodent",
        "evidence_type": "direct_experimental", "verification_status": "verified",
    },
]

_ENTITY_PATTERNS: list[tuple[str, str, str]] = [
    (r"\bcox-?1\b|cyclooxygenase-?1", "cox-1", "enzyme"),
    (r"\bcox-?2\b|cyclooxygenase-?2", "cox-2", "enzyme"),
    (r"\bnf-?k(?:appa)?b\b", "nf-kb", "pathway"),
    (r"\bampk\b", "ampk", "pathway"),
    (r"\bcyp2e1\b", "cyp2e1", "enzyme"),
    (r"\bcyp3a4\b", "cyp3a4", "enzyme"),
    (r"\bnapqi\b", "napqi", "metabolite"),
    (r"\bprostaglandin", "prostaglandin synthesis", "pathway"),
    (r"\bthromboxane", "thromboxane pathway", "pathway"),
    (r"\banti-?inflammatory\b", "anti-inflammatory activity", "endpoint"),
    (r"\bhepatotox", "hepatotoxicity", "disease"),
    (r"\bdissolution\b", "dissolution", "endpoint"),
    (r"\bbioavailability\b", "bioavailability", "endpoint"),
]


class KnowledgeGraphEngine:
    """Provenance-locked NetworkX MultiDiGraph for KG-guided evidence discovery."""

    def __init__(self, *, load_seed: bool = True) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._edge_keys: set[tuple[str, str, str, str]] = set()
        if load_seed:
            for item in _VERIFIED_BIO_SEED:
                self.add_edge_provenance(GraphEdge(**item))

    @staticmethod
    def _node_id(node_type: str, label: str) -> str:
        ntype = node_type.strip().lower()
        if ntype not in NODE_TYPES:
            ntype = "target"
        return f"{ntype}:{label.strip().lower()}"

    def add_node(self, node_type: str, label: str, **attrs: Any) -> str:
        nid = self._node_id(node_type, label)
        if nid not in self.graph:
            self.graph.add_node(nid, node_type=node_type.lower(), label=label.strip(), **attrs)
        return nid

    def add_edge_provenance(self, edge: GraphEdge) -> None:
        """Add an edge only with explicit source provenance."""
        if not edge.source_id or not edge.source_url:
            raise ValueError("Every graph edge must carry source_id and source_url.")
        src_nid = self.add_node(edge.subject_type, edge.subject)
        dst_nid = self.add_node(edge.object_type, edge.object)
        dedup_key = (src_nid, edge.relation, dst_nid, edge.source_id)
        if dedup_key in self._edge_keys:
            return
        self._edge_keys.add(dedup_key)
        self.graph.add_edge(src_nid, dst_nid, **asdict(edge))

    def ingest_source_records(self, records: Sequence[SourceRecord], compounds: Sequence[str]) -> int:
        """Connect retrieved SourceRecords to compound & biological entity nodes without fabricating causal edges."""
        added = 0
        comp_list = [c.strip().lower() for c in compounds if c and c.strip()]
        for rec in records:
            pub_label = rec.pmid or rec.pmc_id or rec.spl_setid or rec.title[:60] or rec.record_id[:12]
            pub_nid = self.add_node("publication", pub_label, title=rec.title, source_url=rec.source_url, provider=rec.provider)
            text_low = f"{rec.title} {rec.content}".lower()

            for comp in comp_list:
                if comp in text_low or comp == rec.compound_name.lower():
                    self.add_edge_provenance(
                        GraphEdge(
                            subject=comp,
                            subject_type="compound",
                            relation="documented_in",
                            object=pub_label,
                            object_type="publication",
                            source_id=rec.record_id,
                            source_url=rec.source_url or "https://pubchem.ncbi.nlm.nih.gov/",
                            evidence_passage=rec.content[:240],
                            experimental_model=rec.experimental_model or "Not specified",
                            species="Not specified",
                            evidence_type=(
                                "contradictory" if rec.stance == "contradicting"
                                else rec.evidence_directness if rec.evidence_directness in {"direct_experimental", "indirect_mechanistic", "computational"}
                                else "indirect_mechanistic"
                            ),
                            verification_status="verified" if rec.provider in {"pubchem", "dailymed", "pubmed", "europepmc"} else "unverified",
                            run_id=rec.run_id,
                        )
                    )
                    added += 1

            # Link publications to mentioned targets/pathways/endpoints as publication-mentions only (not causal!)
            for pat, entity_label, entity_type in _ENTITY_PATTERNS:
                if re.search(pat, text_low):
                    self.add_edge_provenance(
                        GraphEdge(
                            subject=pub_label,
                            subject_type="publication",
                            relation="mentions_entity",
                            object=entity_label,
                            object_type=entity_type,
                            source_id=rec.record_id,
                            source_url=rec.source_url or "https://pubmed.ncbi.nlm.nih.gov/",
                            evidence_passage=rec.content[:240],
                            experimental_model=rec.experimental_model or "Not specified",
                            species="Not specified",
                            evidence_type="indirect_mechanistic",
                            verification_status="unverified",
                        )
                    )
                    added += 1
                    # Ensure node exists cleanly
                    self.add_node(entity_type, entity_label)
            _ = pub_nid
        return added

    def discover_fallback_queries(
        self,
        compounds: Sequence[str],
        targets_pathways: Sequence[str] = (),
        *,
        proposed_modification: str | None = None,
        endpoints: Sequence[str] = (),
        max_queries: int = 4,
    ) -> tuple[list[str], list[list[str]], list[GraphEdge]]:
        """Traverse compound biological relationships to generate targeted fallback literature queries."""
        queries: list[str] = []
        paths: list[list[str]] = []
        traversed_edges: list[GraphEdge] = []

        # Only an explicitly fluorination-related, verified edge can guide this branch.
        comp_nodes = [self._node_id("compound", c) for c in compounds if c and self._node_id("compound", c) in self.graph]
        if proposed_modification:
            for nid in comp_nodes:
                comp_label = self.graph.nodes[nid].get("label", nid)
                for src, _, data in self.graph.in_edges(nid, data=True):
                    if data.get("verification_status") != "verified":
                        continue
                    src_label = self.graph.nodes[src].get("label", src)
                    rel = str(data.get("relation", "analog_of"))
                    if "fluor" in proposed_modification.lower() and "fluor" in rel.lower():
                        paths.append([src_label, rel, comp_label])
                        traversed_edges.append(GraphEdge(**{k: data[k] for k in GraphEdge.__dataclass_fields__ if k in data}))
                        ep = endpoints[0] if endpoints else "anti-inflammatory"
                        q = f'"{src_label}" AND "{ep}"'
                        if q not in queries:
                            queries.append(q)

        for nid in comp_nodes:
            comp_label = self.graph.nodes[nid].get("label", nid)
            for _, dst, data in self.graph.out_edges(nid, data=True):
                if data.get("verification_status") != "verified":
                    continue
                dst_type = self.graph.nodes[dst].get("node_type", "")
                if dst_type == "publication":
                    continue
                dst_label = self.graph.nodes[dst].get("label", dst)
                paths.append([comp_label, str(data.get("relation", "related_to")), dst_label])
                traversed_edges.append(GraphEdge(**{k: data[k] for k in GraphEdge.__dataclass_fields__ if k in data}))
                mod_term = f' AND "{proposed_modification}"' if proposed_modification else ""
                q = f'"{comp_label}" AND "{dst_label}"{mod_term}' if proposed_modification else f'"{comp_label}" AND "{dst_label}"'
                if q not in queries:
                    queries.append(q)
                if len(queries) >= max_queries:
                    break
            if len(queries) >= max_queries:
                break

        # Shared-target path discovery when 2+ compounds share a biological target/pathway
        if len(comp_nodes) >= 2:
            target_sets: list[set[str]] = []
            for nid in comp_nodes:
                targets = {
                    dst for _, dst in self.graph.out_edges(nid)
                    if self.graph.nodes[dst].get("node_type") != "publication"
                }
                target_sets.append(targets)
            shared = set.intersection(*target_sets) if target_sets else set()
            for shared_nid in sorted(shared):
                shared_label = self.graph.nodes[shared_nid].get("label", shared_nid)
                c1 = self.graph.nodes[comp_nodes[0]].get("label", "")
                c2 = self.graph.nodes[comp_nodes[1]].get("label", "")
                paths.append([c1, "shared_target", shared_label, "shared_target", c2])
                q = f'("{c1}" OR "{c2}") AND "{shared_label}"'
                if q not in queries and len(queries) < max_queries:
                    queries.append(q)

        for tp in targets_pathways:
            for c in compounds:
                q = f'"{c}" AND "{tp}"'
                if q not in queries and len(queries) < max_queries:
                    queries.append(q)

        return queries[:max_queries], paths, traversed_edges

    def to_dict(self) -> dict[str, Any]:
        """Serialize graph nodes and provenance edges for audit logs & UI rendering."""
        nodes = [{"id": nid, **attrs} for nid, attrs in self.graph.nodes(data=True)]
        edges = [{"from": u, "to": v, **data} for u, v, data in self.graph.edges(data=True)]
        return {
            "schema_version": 3,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": nodes,
            "edges": edges,
        }


def build_evidence_graph(records: Iterable[Any]) -> dict[str, Any]:
    """Backward-compatible wrapper returning a serialized NetworkX graph dict."""
    engine = KnowledgeGraphEngine(load_seed=False)
    for rec in records:
        if isinstance(rec, SourceRecord):
            engine.ingest_source_records([rec], [rec.compound_name] if rec.compound_name else [])
        elif hasattr(rec, "metadata") and hasattr(rec, "page_content"):
            meta = rec.metadata
            src_id = str(meta.get("source_id") or meta.get("local_path") or "unknown")
            comp = str(meta.get("compound_name") or "paracetamol")
            ekey = hashlib.sha256((src_id + "|" + rec.page_content).encode()).hexdigest()[:16]
            engine.add_edge_provenance(
                GraphEdge(
                    subject=comp,
                    subject_type="compound",
                    relation="documented_in",
                    object=src_id,
                    object_type="publication",
                    source_id=ekey,
                    source_url=str(meta.get("source_url") or "https://pubchem.ncbi.nlm.nih.gov/"),
                    evidence_passage=rec.page_content[:240],
                    evidence_type="indirect_mechanistic",
                    verification_status="unverified",
                )
            )
    return engine.to_dict()


def write_graph(graph: dict[str, Any], target: Path | str) -> Path:
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
