# Proposed Data Schema

The source manifest remains CSV for reviewability. Agent 1 currently uses typed `SourceRecord`/`EvidencePackage` dataclasses with metadata dictionaries and writes extraction, chemistry, graph, and evaluation JSON under `data/processed/`. The source/document schema below remains the cross-agent target; it is not yet one repository-wide Pydantic model. Agent 0's run-scoped research plan is a strict Pydantic v2 model.

## Source/document record

Required: stable `source_id`, `drug_id`, local/original filename, source URL when known, document type, category, acquisition status, SHA-256 for local files, and extraction status. Optional: title, authors, publication year/date, journal/publisher, DOI, PMID, PMCID, license, version/update date, access date, and notes.

Rules:

- `source_id` is stable across filename changes and version relations.
- A new source version receives a new source ID and may link to `supersedes_source_id`; historical versions are retained.
- Use an empty/unknown field for unknown metadata; never fabricate it.
- Hash the exact acquired bytes before parsing.
- Distinguish `acquired`, `metadata_only`, `failed`, `duplicate_not_retained`, and `restricted` statuses.
- Derivative files identify their source ID and transformation/version.

## Evidence/chunk record

```json
{
  "evidence_id": "stable-or-content-derived-id",
  "source_id": "manifest-source-id",
  "text": "extracted passage",
  "page_start": 1,
  "page_end": 1,
  "section": null,
  "char_start": null,
  "char_end": null,
  "extractor": "tool and version",
  "source_type": "review|primary_research|label|reference|other",
  "quality_flags": [],
  "processed_at": "ISO-8601 timestamp"
}
```

## Chemical record

Keep original JSON/SDF paths and hashes. Parsed derived record may contain CID, canonical/isomeric SMILES, InChI/InChIKey, formula, charge, atom/bond counts, 2D/3D designation, conformer provenance, RDKit version, and sanitization/validation errors. All calculated properties identify toolkit and version; raw values remain distinguishable from computed values.

## Claim and graph records

Claims link one or more evidence IDs and identify claim class, source direction (supports/contradicts), date, and uncertainty. Graph nodes reference immutable source/evidence/chemical identifiers; graph edges carry provenance and extraction method. Model-extracted relationships are marked as extracted interpretation and require evidence review.

## Agent 0 query extraction

Current Agent 0 behavior is implemented in `agents/agent0_router.py` as deterministic routing and a validated `cosin.research-query.v1` extraction object. `ResearchOrchestrator` records `agent0_llm_planning: false`; there is no active `agents/research_planner.py` planner or `cosin.research-plan.v1` audit field. Older planner descriptions in historical implementation logs refer to a prior design/implementation state and do not describe the current execution path.

## New run audit (`cosin.research-run.v1`)

The top-level audit schema version is `cosin.research-run.v1`. It carries the stable per-run `request_id`, original `question`, deterministic `router_result` including `research_query`, `experiment_config`, stage statuses/timings, evidence and source records, Agent 2 summary/claims, Agent 3 verification paths, Agent 4 judgment, deterministic scores, errors, and final decision. Current audits separately record `scientific_verdict`, Judge `administrative_decision`, `final_execution_status`, `actual_answer_approved`, `abstained`, and `technical_execution_failure`. Historical audits are not migrated or rewritten.

`experiment_config.models` records configured model IDs, prompt-template versions, generation bounds, context size where available, and RS method version. It also records deterministic Agent 0 status, Agent 3 verification/counter-evidence, KG fallback, and Agent 4 flags for that run.

## Evaluation dataset schema (`cosin.evaluation-dataset.v1`)

`data/evaluation/cosin_research_benchmark_v1.json` contains query cases and nullable annotation fields. Every current case is `UNREVIEWED`, with all gold fields null. A `candidate_sources` record must be marked `candidate_only`; its relevance annotation remains null until expert review. This file is an evaluation scaffold, not a benchmark with measured labels.
