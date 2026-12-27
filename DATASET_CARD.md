# COSIN research benchmark scaffold card

## Identity and purpose

- Dataset ID: `cosin-research-benchmark-v1`
- Schema: `cosin.evaluation-dataset.v1`
- File: `data/evaluation/cosin_research_benchmark_v1.json`
- Purpose: versioned query collection and annotation schema for future evaluation of routing, retrieval, interpretation, verification, abstention, and decisions.

## Contents and labels

The current scaffold has 12 drug-related questions across factual lookup, toxicity, comparisons, combinations, mechanistic questions, chemical modification, formulation, safety, ambiguity, and insufficient-evidence requests. All cases are `UNREVIEWED`; expected workflow/entities, relevant evidence IDs, claim outcomes, scientific verdict, administrative decision, final execution status, answer approval, abstention appropriateness, and technical failure labels are null. The `target_outcome_strata` section documents unpopulated targets; it does not label any case.

Three citations in one case were copied as **candidate-only** sources from a preserved historical run. Their relevance annotations are null. They are not gold evidence or a support/contradiction label.

## Use constraints

Do not report accuracy or retrieval quality from this scaffold. Add expert labels only with documented source verification, annotation instructions, and adjudication. Version each reviewed dataset separately. The current queries are development/evaluation candidates and have no leakage-aware split.
