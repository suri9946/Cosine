"""Read-only PubMed and Europe PMC claim-oriented literature discovery."""

from __future__ import annotations

import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping, Sequence

import requests
from dotenv import load_dotenv

from agents.ollama_client import PROJECT_ROOT
from agents.agent1_coverage import mechanism_question
from agents.contracts import Agent3Input
from agents.retrieval.source_record import make_run_scoped_evidence_id
from agents.retrieval.trial_focus import SENTENCE_BREAK, trial_focus, abstract_headings
from agents.provider_errors import provider_exception_details


load_dotenv(PROJECT_ROOT / ".env", override=False)

NCBI_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
_STOP = {"about", "after", "against", "among", "because", "been", "being", "does", "from", "have",
         "into", "may", "more", "most", "other", "over", "should", "than", "that", "their", "there",
         "these", "this", "those", "through", "under", "using", "what", "when", "which", "while", "with",
         "the", "and", "for", "how", "is", "are", "of", "a", "an", "to", "in", "on", "at", "by",
         "it", "its", "local", "record", "records", "corpus", "listed", "describe", "described",
         "report", "reports", "review", "available", "related", "introducing", "introduce",
         "molecule", "molecules", "can", "could", "improve", "improves", "properties", "property"}


@dataclass(frozen=True)
class LiteratureRecord:
    provider: str
    title: str
    authors: list[str]
    year: str
    journal: str
    doi: str
    pmid: str
    pmcid: str
    abstract: str
    source_url: str
    open_access: bool | None
    license: str | None
    full_text_downloaded: bool = False
    source_id: str = ""
    evidence_id: str = ""
    run_id: str = ""

    def __post_init__(self) -> None:
        # PMID/PMCID/DOI-derived IDs are stable across providers and runs.
        if not self.evidence_id and self.source_id:
            object.__setattr__(self, "evidence_id", self.source_id)


@dataclass(frozen=True)
class ClaimVerification:
    claim_id: str
    status: str
    query: str
    records: list[dict[str, Any]]
    provider_errors: dict[str, str]
    attempt_count: int = 1
    query_history: list[str] = ()  # type: ignore[assignment]
    supporting_records: list[dict[str, Any]] = ()  # type: ignore[assignment]
    contradicting_records: list[dict[str, Any]] = ()  # type: ignore[assignment]
    neutral_records: list[dict[str, Any]] = ()  # type: ignore[assignment]
    original_hypothesis: str = ""
    relevant_records: list[dict[str, Any]] = ()  # type: ignore[assignment]
    run_id: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    provider_error_details: dict[str, dict[str, Any]] = field(default_factory=dict)
    provider_checks: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class SearchPathResult:
    """One separately audited independent literature search path."""

    path_type: str
    status: str
    query: str = ""
    records: list[dict[str, Any]] = field(default_factory=list)
    provider_errors: dict[str, str] = field(default_factory=dict)
    attempt_count: int = 0
    query_history: list[str] = field(default_factory=list)
    claim_id: str | None = None
    run_id: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    rejected_records: list[dict[str, Any]] = field(default_factory=list)
    provider_error_details: dict[str, dict[str, Any]] = field(default_factory=dict)
    provider_checks: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class LiteratureVerificationResult:
    status: str
    claims: list[ClaimVerification]
    warnings: list[str]
    hypothesis_query: str = ""
    hypothesis_records: list[dict[str, Any]] = ()  # type: ignore[assignment]
    run_id: str = ""
    original_hypothesis_search: SearchPathResult | None = None
    claim_searches: list[ClaimVerification] = field(default_factory=list)
    counter_evidence_searches: list[SearchPathResult] = field(default_factory=list)
    claim_path_status: str = "NOT_RUN_NO_AGENT2_CLAIMS"
    agent2_failure: str | None = None
    # Deterministic check of the Agent 1 records that Agent 2 cited (same evidence, re-read from the frozen package).
    agent1_evidence_checks: list[dict[str, Any]] = field(default_factory=list)
    verification_metrics: dict[str, Any] = field(default_factory=dict)


def verification_metrics(
    expected_claim_ids: Sequence[str],
    claim_searches: Sequence[ClaimVerification],
    paths: Sequence[SearchPathResult],
) -> dict[str, Any]:
    """Separate processing/accounting from completed searches and retrieved evidence."""
    expected = list(dict.fromkeys(str(cid) for cid in expected_claim_ids if str(cid)))
    expected_set = set(expected)
    by_id = {item.claim_id: item for item in claim_searches}
    processed_ids = expected_set & set(by_id)
    complete_statuses = {"RECORDS_FOUND", "NO_RECORDS", "IRRELEVANT"}
    completed_ids = {
        cid for cid in expected_set if cid in by_id
        and by_id[cid].status in complete_statuses and by_id[cid].attempt_count > 0
        and not by_id[cid].provider_errors
    }
    candidate_ids = {cid for cid in expected_set if cid in by_id and bool(by_id[cid].records)}
    supporting_ids = {cid for cid in candidate_ids if by_id[cid].supporting_records}
    contradictory_ids = {cid for cid in candidate_ids if by_id[cid].contradicting_records}
    insufficient_ids = {
        cid for cid in completed_ids
        if not by_id[cid].supporting_records and not by_id[cid].contradicting_records
    }
    unassessed_ids = expected_set - completed_ids - insufficient_ids - supporting_ids - contradictory_ids

    provider_rows = [check for path in paths for check in path.provider_checks]
    provider_summary: dict[str, dict[str, int]] = {}
    for check in provider_rows:
        provider = str(check.get("provider") or "unknown")
        counts = provider_summary.setdefault(provider, {"available": 0, "available_empty": 0, "failed": 0})
        state = check.get("status")
        if state == "AVAILABLE":
            counts["available"] += 1
        elif state == "AVAILABLE_EMPTY":
            counts["available_empty"] += 1
        else:
            counts["failed"] += 1

    denominator = len(expected)
    def metric(count: int, label: str) -> dict[str, Any]:
        return {
            "numerator": count, "denominator": denominator,
            "value": count / denominator if denominator else None,
            "status": "EVALUABLE" if denominator else "NOT_EVALUABLE",
            "denominator_definition": label,
        }

    return {
        "expected_claim_count": denominator,
        "claim_processing_coverage": metric(
            len(processed_ids), "unique expected claim IDs with an Agent 3 claim-search path object"
        ),
        "claim_search_completion": metric(
            len(completed_ids), "unique expected claim IDs whose search path completed without provider errors"
        ),
        "claims_with_retrieved_candidate_records": metric(
            len(candidate_ids), "unique expected claim IDs with at least one retained candidate record"
        ),
        "claims_with_supporting_evidence": metric(
            len(supporting_ids), "unique expected claim IDs with at least one candidate labelled supporting"
        ),
        "claims_with_contradictory_evidence": metric(
            len(contradictory_ids), "unique expected claim IDs with at least one candidate labelled contradictory"
        ),
        "claims_with_insufficient_evidence": metric(
            len(insufficient_ids), "completed claim paths with no supporting or contradictory candidate"
        ),
        "claims_remaining_unassessed": metric(
            len(unassessed_ids), "expected claim IDs not resolved by completed evidence classification"
        ),
        "provider_attempts": len(provider_rows),
        "provider_status_counts": provider_summary,
        "legacy_verified_claims_alias": {
            "value": len(processed_ids), "meaning": "claim paths processed/accounted for; not scientific verification"
        },
    }


_PACKAGE_RECORD_FIELDS = (
    "direct_studies", "individual_compound_studies", "related_studies", "kg_guided_studies",
    "supporting_findings", "contradicting_findings", "neutral_findings",
)


def _publication_keys(record: Any) -> set[tuple[str, str]]:
    """External identifiers survive run-specific evidence UUID assignment."""
    keys = set()
    for field in ("pmid", "doi", "pmcid", "pmc_id"):
        raw = record.get(field) if isinstance(record, Mapping) else getattr(record, field, None)
        value = str(raw or "").strip().casefold()
        if value and value not in {"unknown", "n/a", "none"}:
            keys.add((field.replace("_", ""), value.removeprefix("https://doi.org/")))
    return keys


def verify_agent1_evidence(package: Any, claims: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Check every Agent 2 claim against the Agent 1 records it cites.

    Re-reads the frozen EvidencePackage (no model, no network) and reports, per cited record, whether the record exists
    in this run's package, whether the claim's wording is actually present in the record text, and the record's
    Agent 1 relevance. A claim that cites nothing or cites unknown records is flagged, never silently accepted.
    """
    by_id: dict[str, Any] = {}
    for field_name in _PACKAGE_RECORD_FIELDS:
        for record in getattr(package, field_name, ()) or ():
            record_id = str(getattr(record, "record_id", "") or "")
            if record_id:
                by_id.setdefault(record_id, record)
    run_id = str(getattr(package, "run_id", "") or "")

    def tokens(text: str) -> set[str]:
        return {t for t in re.findall(r"[a-z0-9]{4,}", (text or "").casefold())}

    checks: list[dict[str, Any]] = []
    for index, claim in enumerate(claims or (), start=1):
        claim_id = str(claim.get("claim_id") or f"claim-{index}")
        claim_text = str(claim.get("text") or "")
        claim_tokens = tokens(claim_text)
        cited = [str(e) for e in (claim.get("evidence_ids") or [])]
        records: list[dict[str, Any]] = []
        for evidence_id in cited:
            record = by_id.get(evidence_id)
            if record is None:
                records.append({"evidence_id": evidence_id, "in_agent1_package": False, "claim_grounded_in_text": False})
                continue
            text = " ".join(str(getattr(record, "content", "") or getattr(record, "text", "") or "").split())
            normalized_claim = " ".join(claim_text.replace("...", " ").split()).rstrip(".")
            verbatim = bool(normalized_claim) and normalized_claim.casefold() in text.casefold()
            overlap = len(claim_tokens & tokens(text)) / len(claim_tokens) if claim_tokens else 0.0
            records.append({
                "evidence_id": evidence_id,
                "in_agent1_package": getattr(record, "run_id", run_id) == run_id,
                "claim_grounded_in_text": bool(verbatim or overlap >= 0.6),
                "verbatim_in_source": verbatim,
                "token_overlap": round(overlap, 2),
                "agent1_relevance": str(getattr(record, "relevance_category", "") or ""),
                "agent1_stance": str(getattr(record, "stance", "") or ""),
                "provider": str(getattr(record, "provider", "") or ""),
            })
        if not cited:
            status = "NO_CITED_EVIDENCE"
        elif all(r["in_agent1_package"] and r["claim_grounded_in_text"] for r in records):
            status = "GROUNDED_IN_AGENT1_EVIDENCE"
        elif any(r["in_agent1_package"] and r["claim_grounded_in_text"] for r in records):
            status = "PARTIALLY_GROUNDED"
        else:
            status = "NOT_GROUNDED"
        checks.append({"claim_id": claim_id, "status": status, "records": records, "run_id": run_id})
    return checks


class LiteratureVerificationAgent:
    """Search public indexes conservatively; discovery is not claim validation."""

    def __init__(self, *, session: requests.Session | None = None, timeout: tuple[float, float] = (5, 30),
                 max_results_per_provider: int = 5, min_interval: float | None = None,
                 counter_evidence_enabled: bool = True) -> None:
        if max_results_per_provider < 1:
            raise ValueError("max_results_per_provider must be positive")
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_results = max_results_per_provider
        self.counter_evidence_enabled = bool(counter_evidence_enabled)
        self.api_key = os.getenv("NCBI_API_KEY", "").strip()
        self.email = os.getenv("NCBI_EMAIL", "").strip()
        self.tool = os.getenv("NCBI_TOOL", "COSIN").strip() or "COSIN"
        self.min_interval = min_interval if min_interval is not None else (0.34 if self.api_key else 0.5)
        self._last_request = 0.0
        self._lock = threading.Lock()
        self.session.headers.update({"User-Agent": f"COSIN/2.0 (literature search; tool={self.tool})"})

    @staticmethod
    def _query(
        text: str,
        compound_name: str = "",
        compound_aliases: Sequence[str] = (),
        attempt: int = 1,
    ) -> str:
        comp = (compound_name or "").strip().lower()
        trial = trial_focus(text)
        if trial and comp:
            return trial.search(comp)
        aliases: list[str] = [comp] if comp else []
        for alias in compound_aliases:
            a = str(alias).strip()
            if a and a.lower() not in {x.lower() for x in aliases} and len(a) <= 32 and a.isascii():
                aliases.append(a)
            if len(aliases) >= 3:
                break

        text_low = (text or "").casefold()
        if "fluor" in text_low:
            endpoint_terms: list[str] = []
            for marker, terms_for_marker in (
                ("stability", ('"metabolic stability"', '"stability"')),
                ("metabolic", ('"metabolic stability"', '"metabolism"')),
                ("binding", ('"binding affinity"', '"binding"')),
                ("affinity", ('"binding affinity"', '"affinity"')),
                ("pharmacokinetic", ('"pharmacokinetics"', '"pharmacokinetic properties"')),
            ):
                if marker in text_low:
                    endpoint_terms.extend(terms_for_marker)
            endpoint_terms = list(dict.fromkeys(endpoint_terms))
            mod_terms = '("fluorination" OR "fluorinated" OR "fluoro" OR "fluorine")'
            if aliases:
                scope = "(" + " OR ".join(f'"{alias}"' for alias in aliases) + ")"
                mod_terms = f"{scope} AND {mod_terms}"
            if endpoint_terms:
                mod_terms += " AND (" + " OR ".join(endpoint_terms[:8]) + ")"
            return mod_terms

        words = re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", text.lower())
        terms: list[str] = []
        alias_lowers = {a.lower() for a in aliases}
        for word in words:
            if word not in _STOP and word not in alias_lowers and word not in terms:
                terms.append(word)
            if len(terms) >= 5:
                break

        drug_expr = "(" + " OR ".join(f'"{a}"' for a in aliases) + ")" if aliases else ""

        if attempt == 1:
            if drug_expr and terms:
                return drug_expr + " AND " + " AND ".join(f'"{t}"' for t in terms[:4])
            if drug_expr:
                return drug_expr
            return " AND ".join(f'"{t}"' for t in terms[:5])
        if attempt == 2:
            if drug_expr and terms:
                return drug_expr + " AND " + " AND ".join(f'"{t}"' for t in terms[:2])
            return drug_expr or " AND ".join(f'"{t}"' for t in terms[:3])
        if attempt == 3:
            if drug_expr:
                return drug_expr + (" AND " + " AND ".join(f'"{t}"' for t in terms[2:5]) if len(terms) > 2 else "")
            return " OR ".join(f'"{t}"' for t in terms[:4])
        if attempt == 4:
            if drug_expr:
                return drug_expr
            return " OR ".join(f'"{t}"' for t in terms[:3])
        # Attempt 5: broadest keyword fallback
        return " OR ".join(f'"{t}"' for t in terms[:3]) if terms else (drug_expr or text[:80])

    @staticmethod
    def _counter_query(text: str, compound_name: str, compound_aliases: Sequence[str]) -> str:
        trial = trial_focus(text)
        if trial and compound_name:
            return trial.search(compound_name) + ' AND ("no difference" OR "no significant" OR "no increase" OR "no reduction" OR "did not")'
        aliases = list(dict.fromkeys([compound_name, *compound_aliases]))
        aliases = [str(value).strip() for value in aliases if str(value).strip()][:3]
        drug_expr = "(" + " OR ".join(f'"{value}"' for value in aliases) + ")" if aliases else ""
        terms = [
            word for word in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", (text or "").lower())
            if word not in _STOP
        ][:3]
        opposing = '("no significant" OR "no effect" OR "failed to" OR "ineffective" OR "did not improve")'
        scope = " AND ".join([part for part in (drug_expr, *(f'"{term}"' for term in terms)) if part])
        return f"{scope} AND {opposing}" if scope else opposing

    @staticmethod
    def _record_key(record: LiteratureRecord) -> tuple[str, str]:
        if record.pmid:
            return ("pmid", record.pmid)
        if record.doi:
            return ("doi", record.doi.lower())
        if record.pmcid:
            return ("pmcid", record.pmcid.lower())
        return (record.provider.lower(), record.title.casefold())

    @staticmethod
    def _scope_records(
        records: Sequence[LiteratureRecord],
        *,
        run_id: str,
        path_type: str,
        claim_id: str | None = None,
    ) -> list[dict[str, Any]]:
        scoped: list[dict[str, Any]] = []
        for record in records:
            original_id = record.source_id or record.evidence_id or (
                f"pmid:{record.pmid}" if record.pmid else
                f"pmcid:{record.pmcid}" if record.pmcid else
                f"doi:{record.doi.lower()}" if record.doi else
                f"{record.provider}:{record.title}"
            )
            evidence_id = make_run_scoped_evidence_id(run_id, original_id) if run_id else original_id
            data = asdict(replace(record, evidence_id=evidence_id, run_id=run_id))
            data.update({
                "original_source_id": original_id,
                "retrieval_agent": "agent3",
                "retrieval_path": path_type,
                "claim_ids": [claim_id] if claim_id else [],
                "provenance": [path_type, f"provider:{record.provider}"],
                "provider_provenance": [record.provider],
            })
            scoped.append(data)
        return scoped

    def _run_search_path(
        self,
        *,
        path_type: str,
        query: str,
        run_id: str,
        claim_id: str | None = None,
        queries: Sequence[str] | None = None,
        stop_after_first_hit: bool = False,
    ) -> SearchPathResult:
        planned_queries = list(dict.fromkeys([str(q) for q in (queries or [query]) if str(q).strip()]))
        history: list[str] = []
        found: dict[tuple[str, str], LiteratureRecord] = {}
        provider_provenance: dict[tuple[str, str], set[str]] = {}
        errors: dict[str, str] = {}
        error_details: dict[str, dict[str, Any]] = {}
        provider_checks: list[dict[str, Any]] = []
        searches = (("PubMed", self._search_pubmed), ("Europe PMC", self._search_europe_pmc))
        for submitted_query in planned_queries:
            history.append(submitted_query)
            for provider, search in searches:
                try:
                    provider_records = list(search(submitted_query))
                    provider_checks.append({
                        "provider": provider,
                        "status": "AVAILABLE" if provider_records else "AVAILABLE_EMPTY",
                        "record_count": len(provider_records),
                    })
                    for record in provider_records:
                        key = self._record_key(record)
                        if key not in found or (not found[key].abstract and record.abstract):
                            found[key] = record
                        provider_provenance.setdefault(key, set()).add(provider)
                except Exception as exc:
                    detail = provider_exception_details(exc)
                    errors[provider] = type(exc).__name__
                    error_details[provider] = detail
                    provider_checks.append({
                        "provider": provider, "status": "FAILED",
                        "failure_category": detail["category"],
                        "exception_chain": detail["exception_chain"],
                    })
            if stop_after_first_hit and found:
                break
        records = self._scope_records(list(found.values()), run_id=run_id, path_type=path_type, claim_id=claim_id)
        for key, data in zip(found.keys(), records):
            data["provider_provenance"] = sorted(provider_provenance.get(key, set()))
            data["provenance"] = sorted(set(data.get("provenance", []) + [f"provider:{provider}" for provider in provider_provenance.get(key, set())]))
        if records and errors:
            status = "PARTIAL"
        elif records:
            status = "RECORDS_FOUND"
        elif errors and len(errors) == len(searches):
            status = "TIMEOUT" if all("timeout" in error.casefold() for error in errors.values()) else "UNAVAILABLE"
        elif errors:
            status = "PARTIAL"
        else:
            status = "NO_RECORDS"
        return SearchPathResult(
            path_type=path_type,
            status=status,
            query=query,
            records=records,
            provider_errors=errors,
                attempt_count=len(history),
            query_history=history,
            claim_id=claim_id,
            run_id=run_id,
            evidence_ids=[str(item["evidence_id"]) for item in records],
            provider_error_details=error_details,
            provider_checks=provider_checks,
        )

    @staticmethod
    def _classify_record_stance(record_dict: dict[str, Any], claim: str = "") -> str:
        """Conservative candidate tags. Never infer direction from an isolated keyword."""
        target = " ".join(claim.casefold().split()).rstrip(".")
        if len(target.split()) < 4:
            return "neutral"
        sentences = SENTENCE_BREAK.split(abstract_headings(str(record_dict.get("abstract") or "")))
        for sentence in sentences:
            text = re.sub(r"^(?:results?|findings?|conclusions?):\s*", "", sentence.strip(), flags=re.I)
            text = " ".join(text.casefold().split()).rstrip(".")
            if text == target:
                return "supporting"
            if text.replace(" did not ", " ") == target or target.replace(" did not ", " ") == text:
                return "contradicting"
        return "neutral"

    @staticmethod
    def _is_claim_relevant(claim_text: str, original_hypothesis: str, compound_name: str) -> bool:
        if not original_hypothesis or not original_hypothesis.strip():
            return True
        question = original_hypothesis.casefold()
        claim = claim_text.casefold()
        trial = trial_focus(original_hypothesis)
        if trial and compound_name:
            return trial.relevant_claim(claim_text, [compound_name])
        if "fluor" in question:
            if not re.search(r"\bfluor\w*\b|\btrifluoromethyl\w*\b|\bcf3\b", claim):
                return False
            endpoint_patterns = []
            if "stability" in question or "metabolic" in question:
                endpoint_patterns.append(r"\b(?:metabolic\s+)?stability\b|\bmetabolism\b")
            if "binding" in question or "affinity" in question:
                endpoint_patterns.append(r"\bbinding\b|\baffinity\b")
            if "pharmacokinetic" in question or re.search(r"\bpk\b", question):
                endpoint_patterns.append(r"\bpharmacokinetic\w*\b|\bpk\b")
            if endpoint_patterns and not any(re.search(pattern, claim) for pattern in endpoint_patterns):
                return False
            if compound_name and not re.search(rf"(?<![a-z0-9]){re.escape(compound_name.casefold())}(?![a-z0-9])", claim):
                return False
            return True
        # A search candidate may only mention the compound. Grade direction
        # separately against the exact claim, after collecting the candidates.
        hyp_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", f"{original_hypothesis} {compound_name}".lower()) if w not in _STOP}
        claim_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", claim) if w not in _STOP}
        overlap = hyp_tokens & claim_tokens
        required = 2 if len(hyp_tokens) >= 4 else 1
        if compound_name and compound_name.casefold() not in claim:
            return False
        return len(overlap) >= required

    @classmethod
    def _filter_search_path(cls, path: SearchPathResult, hypothesis: str, compound_name: str) -> SearchPathResult:
        """Keep only candidate papers that meet the hypothesis-specific topic anchors."""
        kept: list[dict[str, Any]] = []
        rejected = list(path.rejected_records)
        trial = trial_focus(hypothesis) if compound_name else None
        for raw in path.records:
            record = dict(raw)
            if trial:
                sentence = trial.finding(str(record.get("title") or ""), str(record.get("abstract") or ""), [compound_name])
                if sentence and _publication_keys(record):
                    record["relevance_category"] = "TRIAL_COMPARISON_CANDIDATE"
                    record["evidence_directness"] = "direct_experimental"
                    record["experimental_model"] = "Randomized trial"
                    record["study_type"] = "Randomized placebo comparison"
                    record["comparison_passage"] = sentence
                    kept.append(record)
                else:
                    record["relevance_category"] = "NO_MATCHING_TRIAL_RESULT"
                    rejected.append(record)
                continue
            text = f"{record.get('title', '')} {record.get('abstract', '')}"
            if cls._is_claim_relevant(text, hypothesis, compound_name):
                record["relevance_category"] = (
                    "CLOSELY_RELATED_EXPERIMENTAL_EVIDENCE" if "fluor" in hypothesis.casefold()
                    else "MECHANISM_SEARCH_CANDIDATE" if mechanism_question(hypothesis)
                    else "DIRECTLY_RELEVANT"
                )
                kept.append(record)
            else:
                record["relevance_category"] = "IRRELEVANT_EVIDENCE"
                rejected.append(record)
        if kept:
            status = "PARTIAL" if path.status == "PARTIAL" else "RECORDS_FOUND"
        elif path.provider_errors:
            status = path.status
        elif path.records:
            status = "IRRELEVANT"
        else:
            status = path.status
        return replace(path, status=status, records=kept, evidence_ids=[str(r.get("evidence_id", "")) for r in kept if r.get("evidence_id")], rejected_records=rejected)

    def _get_json(self, url: str, params: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()
        response = self.session.get(url, params=dict(params), timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("API returned a JSON value with an unexpected shape")
        return payload

    def _ncbi_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"tool": self.tool, "retmode": "json"}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _search_pubmed(self, query: str) -> list[LiteratureRecord]:
        params = self._ncbi_params()
        params.update({"db": "pubmed", "term": query, "retmax": self.max_results, "sort": "relevance"})
        search = self._get_json(f"{NCBI_EUTILS}/esearch.fcgi", params)
        search_result = search.get("esearchresult")
        if not isinstance(search_result, dict) or not isinstance(search_result.get("idlist"), list):
            raise ValueError("NCBI ESearch returned an unexpected response shape")
        ids = search_result["idlist"]
        if not ids:
            return []
        summary_params = self._ncbi_params()
        summary_params.update({"db": "pubmed", "id": ",".join(str(i) for i in ids)})
        summary_payload = self._get_json(f"{NCBI_EUTILS}/esummary.fcgi", summary_params)
        summary = summary_payload.get("result")
        if not isinstance(summary, dict):
            raise ValueError("NCBI ESummary returned an unexpected response shape")
        # ESummary supplies bibliographic metadata only. Fetch abstracts in one
        # batch so Agent 2 receives study findings instead of title-only records.
        abstracts: dict[str, str] = {}
        try:
            fetch_params = self._ncbi_params()
            fetch_params.update({"db": "pubmed", "id": ",".join(str(i) for i in ids), "retmode": "xml"})
            with self._lock:
                wait = self.min_interval - (time.monotonic() - self._last_request)
                if wait > 0:
                    time.sleep(wait)
                self._last_request = time.monotonic()
            response = self.session.get(f"{NCBI_EUTILS}/efetch.fcgi", params=fetch_params, timeout=self.timeout)
            response.raise_for_status()
            root = ET.fromstring(response.text)
            for article in root.findall(".//PubmedArticle"):
                pmid_node = article.find(".//MedlineCitation/PMID")
                pmid = (pmid_node.text or "").strip() if pmid_node is not None else ""
                abstract_parts: list[str] = []
                for part in article.findall(".//Abstract/AbstractText"):
                    text = " ".join("".join(part.itertext()).split())
                    if text:
                        label = str(part.attrib.get("Label") or part.attrib.get("NlmCategory") or "").strip()
                        abstract_parts.append(f"{label}: {text}" if label else text)
                if pmid and abstract_parts:
                    abstracts[pmid] = " ".join(abstract_parts)
        except (requests.RequestException, ET.ParseError, ValueError):
            # Keep the metadata records if abstracts are unavailable; Agent 2
            # explicitly treats those records as citation-only evidence.
            abstracts = {}
        records: list[LiteratureRecord] = []
        for pmid in summary.get("uids", ids):
            item = summary.get(str(pmid), {})
            if not isinstance(item, dict):
                continue
            authors = item.get("authors", [])
            identifiers = {str(a.get("idtype") or "").lower(): str(a.get("value") or "")
                           for a in item.get("articleids") or [] if isinstance(a, dict)}
            records.append(LiteratureRecord(
                provider="PubMed", title=str(item.get("title", "")).strip(),
                authors=[str(a.get("name", "")) for a in authors if isinstance(a, dict) and a.get("name")],
                year=str(item.get("pubdate", ""))[:4], journal=str(item.get("fulljournalname", item.get("source", ""))),
                doi=identifiers.get("doi", ""), pmid=str(pmid), pmcid=identifiers.get("pmc", ""),
                abstract=abstracts.get(str(pmid), ""),
                source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", open_access=None, license=None,
                source_id=f"pmid:{pmid}",
            ))
        return records

    def _search_europe_pmc(self, query: str) -> list[LiteratureRecord]:
        params = {"query": query, "format": "json", "resultType": "core", "pageSize": self.max_results}
        payload = self._get_json(f"{EUROPE_PMC}/search", params)
        result_list = payload.get("resultList")
        if not isinstance(result_list, dict) or not isinstance(result_list.get("result"), list):
            raise ValueError("Europe PMC returned an unexpected response shape")
        records: list[LiteratureRecord] = []
        for item in result_list["result"]:
            if not isinstance(item, dict):
                continue
            authors_text = str(item.get("authorString", ""))
            is_oa = item.get("isOpenAccess")
            records.append(LiteratureRecord(
                provider="Europe PMC", title=str(item.get("title", "")).strip(),
                authors=[a.strip() for a in authors_text.split(",") if a.strip()],
                year=str(item.get("pubYear") or ""), journal=str(item.get("journalTitle") or
                    ((item.get("journalInfo") or {}).get("journal") or {}).get("title") or ""),
                doi=str(item.get("doi") or ""), pmid=str(item.get("pmid") or ""),
                pmcid=str(item.get("pmcid") or ""), abstract=abstract_headings(str(item.get("abstractText") or "")),
                source_url=(f"https://europepmc.org/article/MED/{item['pmid']}" if item.get("pmid")
                            else f"https://europepmc.org/article/PMC/{item['pmcid']}" if item.get("pmcid")
                            else f"https://doi.org/{item['doi']}" if item.get("doi") else ""),
                open_access=(str(is_oa).upper() in {"Y", "TRUE", "1"} if is_oa is not None else None),
                license=str(item.get("license", "")) or None,
                source_id=(f"pmid:{item['pmid']}" if item.get("pmid") else
                           f"pmcid:{item['pmcid']}" if item.get("pmcid") else
                           f"doi:{str(item.get('doi', '')).lower()}" if item.get("doi") else
                           f"epmc:{item.get('id', '')}"),
            ))
        return records

    def verify(
        self,
        claims: Sequence[Mapping[str, Any]] | Agent3Input,
        *,
        compound_name: str = "",
        compound_aliases: Sequence[str] = (),
        original_hypothesis: str = "",
        structured_summary: Mapping[str, Any] | None = None,
        max_attempts: int | None = None,
    ) -> LiteratureVerificationResult:
        run_id = ""
        agent2_failure: str | None = None
        claims_input = claims
        if isinstance(claims, Agent3Input):
            handoff = claims
            run_id = handoff.run_id
            agent2_failure = handoff.agent2_failure
            original_hypothesis = handoff.original_hypothesis
            structured_summary = handoff.agent2_summary
            claims = handoff.agent2_claims
            extraction = handoff.evidence_package.router_extraction
            package_compounds = list(extraction.get("compounds") or [])
            compound_name = compound_name or (package_compounds[0] if package_compounds else "")
            aliases = list(compound_aliases)
            for vals in (extraction.get("compound_synonyms") or {}).values():
                aliases.extend(str(v) for v in vals)
            compound_aliases = list(dict.fromkeys([*package_compounds, *aliases]))
        elif structured_summary is not None:
            structured_summary = dict(structured_summary)
        attempts_limit = max_attempts or int(os.getenv("MAX_VERIFICATION_ATTEMPTS", "5"))
        attempts_limit = max(1, min(attempts_limit, 5))
        claim_items = list(claims or ())
        trial = trial_focus(original_hypothesis) if compound_name else None

        hypothesis_query = self._query(
            original_hypothesis, compound_name=compound_name,
            compound_aliases=compound_aliases, attempt=1,
        )
        hypothesis_path = self._run_search_path(
            path_type="ORIGINAL_HYPOTHESIS", query=hypothesis_query, run_id=run_id,
        )
        hypothesis_path = self._filter_search_path(hypothesis_path, original_hypothesis, compound_name)

        claim_results: list[ClaimVerification] = []
        counter_paths: list[SearchPathResult] = []
        initial_sources = {}
        if isinstance(claims_input, Agent3Input):
            for group in _PACKAGE_RECORD_FIELDS:
                for source in getattr(handoff.evidence_package, group, ()) or ():
                    initial_sources[source.record_id] = _publication_keys(source)
        for index, claim in enumerate(claim_items, start=1):
            claim_id = str(claim.get("claim_id") or f"claim-{index}")
            claim_text = claim.get("text")
            if not isinstance(claim_text, str) or not claim_text.strip():
                claim_results.append(ClaimVerification(
                    claim_id, "INVALID_CLAIM", "", [], {"input": "claim text missing"},
                    0, [], [], [], [], original_hypothesis, [], run_id,
                ))
                continue

            if not self._is_claim_relevant(claim_text, original_hypothesis, compound_name):
                claim_results.append(ClaimVerification(
                    claim_id=claim_id,
                    status="IRRELEVANT",
                    query="",
                    records=[],
                    provider_errors={},
                    attempt_count=0,
                    query_history=[],
                    supporting_records=[],
                    contradicting_records=[],
                    neutral_records=[],
                    original_hypothesis=original_hypothesis,
                    relevant_records=[],
                    run_id=run_id,
                    evidence_ids=[],
                ))
                continue

            query_history: list[str] = []
            if trial:
                # The quoted result often omits the trial acronym. Preserve
                # the original scope rather than searching its first words.
                query_history.append(hypothesis_query + ' AND ("randomly assigned" OR "randomized" OR "randomised")')
                if attempts_limit > 1:
                    query_history.append(hypothesis_query)
            else:
                for attempt in range(1, attempts_limit + 1):
                    query = self._query(
                        claim_text, compound_name=compound_name,
                        compound_aliases=compound_aliases, attempt=attempt,
                    )
                    if query not in query_history:
                        query_history.append(query)
            claim_path = self._run_search_path(
                path_type="CLAIM",
                query=query_history[0] if query_history else "",
                queries=query_history,
                run_id=run_id,
                claim_id=claim_id,
                stop_after_first_hit=True,
            )
            claim_path = self._filter_search_path(claim_path, original_hypothesis, compound_name)
            records = claim_path.records
            relevant_records = records
            supporting, contradicting, neutral = [], [], []
            groups = {"supporting": supporting, "contradicting": contradicting, "neutral": neutral}
            cited_keys = set()
            for cited_id in claim.get("evidence_ids") or []:
                cited_keys.update(initial_sources.get(cited_id, ()))
            for record in records:
                repeated = bool(cited_keys & _publication_keys(record))
                record["rediscovered_agent1_source"] = repeated
                groups["neutral" if repeated else self._classify_record_stance(record, claim_text)].append(record)
            claim_results.append(ClaimVerification(
                claim_id=claim_id,
                status=claim_path.status,
                query=claim_path.query,
                records=records,
                provider_errors=claim_path.provider_errors,
                attempt_count=claim_path.attempt_count,
                query_history=claim_path.query_history,
                supporting_records=supporting,
                contradicting_records=contradicting,
                neutral_records=neutral,
                original_hypothesis=original_hypothesis,
                relevant_records=relevant_records,
                run_id=run_id,
                evidence_ids=[str(record.get("evidence_id", "")) for record in records if record.get("evidence_id")],
                provider_error_details=claim_path.provider_error_details,
                provider_checks=claim_path.provider_checks,
            ))

            if self.counter_evidence_enabled:
                counter_query = self._counter_query(
                    original_hypothesis if trial else claim_text, compound_name, compound_aliases,
                )
                if trial:
                    counter_query = hypothesis_query + ' AND ("no difference" OR "not significantly" OR "similar rates" OR "did not differ")'
                counter_paths.append(self._filter_search_path(self._run_search_path(
                    path_type="COUNTER_EVIDENCE",
                    query=counter_query,
                    run_id=run_id,
                    claim_id=claim_id,
                ), original_hypothesis, compound_name))

        # Always run a counter-evidence search against the researcher's exact
        # hypothesis, including when Agent 2 supplied no claims.
        if self.counter_evidence_enabled:
            hypothesis_counter_query = self._counter_query(
                original_hypothesis, compound_name, compound_aliases,
            )
            counter_paths.insert(0, self._filter_search_path(self._run_search_path(
                path_type="COUNTER_EVIDENCE",
                query=hypothesis_counter_query,
                run_id=run_id,
            ), original_hypothesis, compound_name))

        agent1_checks = (verify_agent1_evidence(handoff.evidence_package, claim_items)
                         if isinstance(claims_input, Agent3Input) else [])
        paths = [hypothesis_path, *claim_results, *counter_paths]
        complete_path_statuses = {"RECORDS_FOUND", "NO_RECORDS", "IRRELEVANT"}
        all_unavailable = bool(paths) and all(path.status in {"UNAVAILABLE", "TIMEOUT"} for path in paths)
        if not claim_results:
            if all_unavailable:
                overall = "UNAVAILABLE"
            elif self.counter_evidence_enabled and all(path.status in complete_path_statuses and not path.provider_errors for path in paths):
                overall = "HYPOTHESIS_SEARCH_COMPLETED"
            else:
                overall = "PARTIALLY_COMPLETED"
            claim_path_status = "SKIPPED_NO_VALID_CLAIMS"
        else:
            claim_paths_complete = all(
                item.status in complete_path_statuses and not item.provider_errors
                for item in claim_results
            )
            if not self.counter_evidence_enabled:
                overall = "PARTIALLY_COMPLETED"
                claim_path_status = "CLAIM_VERIFICATION_COMPLETED" if claim_paths_complete else "PARTIALLY_COMPLETED"
            elif all_unavailable:
                overall = "UNAVAILABLE"
                claim_path_status = "UNAVAILABLE"
            elif claim_paths_complete:
                claim_path_status = "CLAIM_VERIFICATION_COMPLETED"
                overall = (
                    "CLAIM_VERIFICATION_COMPLETED"
                    if all(path.status in complete_path_statuses and not path.provider_errors for path in paths)
                    else "PARTIALLY_COMPLETED"
                )
            else:
                overall = "PARTIALLY_COMPLETED"
                claim_path_status = "PARTIALLY_COMPLETED"
        return LiteratureVerificationResult(
            status=overall,
            claims=claim_results,
            warnings=[
                "Search results are candidate literature records; retrieval alone does not establish support or contradiction.",
                "Only indexed abstracts/metadata are returned. No full text was downloaded; verify individual reuse terms before any later retrieval.",
                *([] if self.counter_evidence_enabled else ["Counter-evidence retrieval was disabled by the selected experiment configuration."]),
            ],
            hypothesis_query=hypothesis_path.query,
            hypothesis_records=hypothesis_path.records,
            run_id=run_id,
            original_hypothesis_search=hypothesis_path,
            claim_searches=claim_results,
            counter_evidence_searches=counter_paths,
            claim_path_status=claim_path_status,
            agent2_failure=agent2_failure,
            agent1_evidence_checks=agent1_checks,
            verification_metrics=verification_metrics(
                [str(item.get("claim_id") or "") for item in claim_items],
                claim_results,
                [hypothesis_path, *claim_results, *counter_paths],
            ),
        )

    def close(self) -> None:
        self.session.close()
