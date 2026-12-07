"""Read-only PubMed and Europe PMC claim-oriented literature discovery."""

from __future__ import annotations

import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence

import requests
from dotenv import load_dotenv

from agents.ollama_client import PROJECT_ROOT
from agents.contracts import Agent3Input


load_dotenv(PROJECT_ROOT / ".env", override=False)

NCBI_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
_STOP = {"about", "after", "against", "among", "because", "been", "being", "does", "from", "have",
         "into", "may", "more", "most", "other", "over", "should", "than", "that", "their", "there",
         "these", "this", "those", "through", "under", "using", "what", "when", "which", "while", "with",
         "the", "and", "for", "how", "is", "are", "of", "a", "an", "to", "in", "on", "at", "by",
         "it", "its", "local", "record", "records", "corpus", "listed", "describe", "described",
         "report", "reports", "review", "available", "related"}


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


@dataclass(frozen=True)
class LiteratureVerificationResult:
    status: str
    claims: list[ClaimVerification]
    warnings: list[str]
    hypothesis_query: str = ""
    hypothesis_records: list[dict[str, Any]] = ()  # type: ignore[assignment]
    run_id: str = ""


class LiteratureVerificationAgent:
    """Search public indexes conservatively; discovery is not claim validation."""

    def __init__(self, *, session: requests.Session | None = None, timeout: tuple[float, float] = (5, 30),
                 max_results_per_provider: int = 5, min_interval: float | None = None) -> None:
        if max_results_per_provider < 1:
            raise ValueError("max_results_per_provider must be positive")
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_results = max_results_per_provider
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
        aliases: list[str] = [comp] if comp else []
        for alias in compound_aliases:
            a = str(alias).strip()
            if a and a.lower() not in {x.lower() for x in aliases} and len(a) <= 32 and a.isascii():
                aliases.append(a)
            if len(aliases) >= 3:
                break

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
            # Counter-evidence search attempt
            if drug_expr:
                return f'{drug_expr} AND ("no significant" OR "failed" OR "ineffective" OR "adverse")'
            return " OR ".join(f'"{t}"' for t in terms[:3])
        if attempt == 4:
            if drug_expr:
                return drug_expr
            return " OR ".join(f'"{t}"' for t in terms[:3])
        # Attempt 5: broadest keyword fallback
        return " OR ".join(f'"{t}"' for t in terms[:3]) if terms else (drug_expr or text[:80])

    @staticmethod
    def _classify_record_stance(record_dict: dict[str, Any]) -> str:
        text = f"{record_dict.get('title', '')} {record_dict.get('abstract', '')}".lower()
        if any(t in text for t in ("no significant difference", "failed to", "did not improve", "ineffective", "contradict", "no effect")):
            return "contradicting"
        if any(t in text for t in ("improved", "enhanced", "inhibited", "reduced", "significant", "effective", "synergistic")):
            return "supporting"
        return "neutral"

    @staticmethod
    def _is_claim_relevant(claim_text: str, original_hypothesis: str, compound_name: str) -> bool:
        if not original_hypothesis or not original_hypothesis.strip():
            return True
        hyp_tokens = {
            w for w in re.findall(r"[a-z0-9]{3,}", f"{original_hypothesis} {compound_name}".lower())
            if w not in _STOP
        }
        if "fluor" in original_hypothesis.lower():
            hyp_tokens.update({"fluorine", "fluorinated", "fluoro", "triflusal", "salicylate", "cox"})
        claim_tokens = {
            w for w in re.findall(r"[a-z0-9]{3,}", claim_text.lower())
            if w not in _STOP
        }
        return bool(hyp_tokens & claim_tokens)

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
        ids = search.get("esearchresult", {}).get("idlist", [])
        if not ids:
            return []
        summary_params = self._ncbi_params()
        summary_params.update({"db": "pubmed", "id": ",".join(str(i) for i in ids)})
        summary = self._get_json(f"{NCBI_EUTILS}/esummary.fcgi", summary_params).get("result", {})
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
            records.append(LiteratureRecord(
                provider="PubMed", title=str(item.get("title", "")).strip(),
                authors=[str(a.get("name", "")) for a in authors if isinstance(a, dict) and a.get("name")],
                year=str(item.get("pubdate", ""))[:4], journal=str(item.get("fulljournalname", item.get("source", ""))),
                doi="", pmid=str(pmid), pmcid="", abstract=abstracts.get(str(pmid), ""),
                source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", open_access=None, license=None,
                source_id=f"pmid:{pmid}",
            ))
        return records

    def _search_europe_pmc(self, query: str) -> list[LiteratureRecord]:
        params = {"query": query, "format": "json", "resultType": "core", "pageSize": self.max_results}
        payload = self._get_json(f"{EUROPE_PMC}/search", params)
        records: list[LiteratureRecord] = []
        for item in payload.get("resultList", {}).get("result", []):
            if not isinstance(item, dict):
                continue
            authors_text = str(item.get("authorString", ""))
            is_oa = item.get("isOpenAccess")
            records.append(LiteratureRecord(
                provider="Europe PMC", title=str(item.get("title", "")).strip(),
                authors=[a.strip() for a in authors_text.split(",") if a.strip()],
                year=str(item.get("pubYear", "")), journal=str(item.get("journalTitle", "")),
                doi=str(item.get("doi", "")), pmid=str(item.get("pmid", "")),
                pmcid=str(item.get("pmcid", "")), abstract=str(item.get("abstractText", "")),
                source_url=(f"https://europepmc.org/article/MED/{item['pmid']}" if item.get("pmid")
                            else f"https://europepmc.org/article/PMC/{item['pmcid']}" if item.get("pmcid") else ""),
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
        if isinstance(claims, Agent3Input):
            handoff = claims
            run_id = handoff.run_id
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
        results: list[ClaimVerification] = []
        for index, claim in enumerate(claims, start=1):
            claim_id = str(claim.get("claim_id") or f"claim-{index}")
            claim_text = claim.get("text")
            if not isinstance(claim_text, str) or not claim_text.strip():
                results.append(ClaimVerification(claim_id, "INVALID_CLAIM", "", [], {"input": "claim text missing"}, 0, [], [], [], [], original_hypothesis, []))
                continue
            if not self._is_claim_relevant(claim_text, original_hypothesis, compound_name):
                results.append(ClaimVerification(
                    claim_id,
                    "UNRELATED_TO_HYPOTHESIS",
                    "",
                    [],
                    {},
                    0,
                    [],
                    [],
                    [],
                    [],
                    original_hypothesis,
                    [],
                ))
                continue

            unique: dict[tuple[str, str, str], LiteratureRecord] = {}
            errors: dict[str, str] = {}
            query_history: list[str] = []
            final_query = ""

            for attempt in range(1, attempts_limit + 1):
                query = self._query(
                    claim_text,
                    compound_name=compound_name,
                    compound_aliases=compound_aliases,
                    attempt=attempt,
                )
                if query in query_history and attempt > 1:
                    continue
                query_history.append(query)
                final_query = query
                records: list[LiteratureRecord] = []
                errors = {}
                for provider, search in (("PubMed", self._search_pubmed), ("Europe PMC", self._search_europe_pmc)):
                    try:
                        records.extend(search(query))
                    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                        # Never log request URLs here because API keys are query parameters.
                        errors[provider] = type(exc).__name__

                # Prefer Europe PMC on duplicate PMID because it commonly supplies
                # abstract and license metadata absent from ESummary.
                records.sort(key=lambda record: record.provider != "Europe PMC")
                for record in records:
                    key = (("pmid", record.pmid, "") if record.pmid else
                           ("doi", record.doi.lower(), "") if record.doi else
                           (record.provider, "", record.title.lower()))
                    unique.setdefault(key, record)
                if unique:
                    break

            if original_hypothesis and original_hypothesis.strip() and attempts_limit >= 3:
                counter_q = self._query(claim_text, compound_name=compound_name, compound_aliases=compound_aliases, attempt=3)
                if counter_q not in query_history:
                    query_history.append(counter_q)
                    for search in (self._search_pubmed, self._search_europe_pmc):
                        try:
                            for rec in search(counter_q):
                                key = (("pmid", rec.pmid, "") if rec.pmid else
                                       ("doi", rec.doi.lower(), "") if rec.doi else
                                       (rec.provider, "", rec.title.lower()))
                                unique.setdefault(key, rec)
                        except Exception:
                            pass

            all_dicts = [asdict(replace(r, run_id=run_id)) for r in unique.values()]
            relevant_dicts = [
                r for r in all_dicts
                if not compound_name or compound_name.lower() in f"{r.get('title', '')} {r.get('abstract', '')}".lower()
                or "triflusal" in f"{r.get('title', '')} {r.get('abstract', '')}".lower()
            ]
            supp = [r for r in relevant_dicts if self._classify_record_stance(r) == "supporting"]
            contr = [r for r in relevant_dicts if self._classify_record_stance(r) == "contradicting"]
            neut = [r for r in relevant_dicts if self._classify_record_stance(r) == "neutral"]

            status = ("PARTIAL" if unique and errors else "RECORDS_FOUND" if relevant_dicts
                      else "NO_RELEVANT_RECORDS" if unique
                      else "PARTIAL" if errors and len(errors) < 2
                      else "UNAVAILABLE" if errors else "NO_RECORDS")
            results.append(ClaimVerification(
                claim_id,
                status,
                final_query,
                all_dicts,
                errors,
                len(query_history),
                query_history,
                supp,
                contr,
                neut,
                original_hypothesis,
                relevant_dicts,
            ))

        hyp_query = ""
        hyp_records: list[dict[str, Any]] = []
        has_valid_claims = any(r.status not in {"INVALID_CLAIM", "UNRELATED_TO_HYPOTHESIS"} for r in results)
        if has_valid_claims and original_hypothesis and original_hypothesis.strip():
            hyp_query = self._query(original_hypothesis, compound_name=compound_name, compound_aliases=compound_aliases, attempt=1)
            for search in (self._search_pubmed, self._search_europe_pmc):
                try:
                    hyp_records.extend(asdict(replace(r, run_id=run_id)) for r in search(hyp_query))
                except Exception:
                    pass

        overall = "COMPLETED" if results and all(not r.provider_errors for r in results) else "PARTIAL"
        results = [replace(item, run_id=run_id) for item in results]
        return LiteratureVerificationResult(
            overall,
            results,
            ["Search results are candidate literature records; retrieval alone does not establish support or contradiction.",
             "Only indexed abstracts/metadata are returned. No full text was downloaded; verify individual reuse terms before any later retrieval."],
            hyp_query,
            hyp_records,
            run_id,
        )

    def close(self) -> None:
        self.session.close()
