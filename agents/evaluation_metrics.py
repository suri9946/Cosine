"""Transparent metrics for annotated retrieval and decision benchmark slices.

Unannotated cases are explicitly non-evaluable; they never receive an implicit
negative label.
"""

from __future__ import annotations

from collections import Counter
from math import log2, sqrt
import re
from typing import Any, Sequence


def wilson_interval(successes: int, trials: int, *, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Two-sided Wilson score interval for a binomial proportion, or None at n=0."""
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("require 0 <= successes <= trials")
    if trials == 0:
        return None
    p = successes / trials
    z2 = z * z
    den = 1 + z2 / trials
    center = (p + z2 / (2 * trials)) / den
    margin = z * sqrt((p * (1 - p) + z2 / (4 * trials)) / trials) / den
    return max(0.0, center - margin), min(1.0, center + margin)


def retrieval_metrics(
    relevant_ids: Sequence[str] | None,
    ranked_ids: Sequence[str],
    *,
    k: int = 5,
) -> dict[str, object]:
    """Compute binary relevance Precision/Recall@K, MRR, and nDCG@K."""
    if k < 1:
        raise ValueError("k must be positive")
    if relevant_ids is None:
        return {"status": "NOT_EVALUABLE", "reason": "relevant evidence IDs are unannotated", "k": k}
    relevant = {str(value) for value in relevant_ids if str(value)}
    if not relevant:
        return {"status": "NOT_EVALUABLE", "reason": "no expert relevance labels are present", "k": k}
    ranked = [str(value) for value in ranked_ids if str(value)]
    top = ranked[:k]
    hits = [1 if item in relevant else 0 for item in top]
    hit_count = sum(hits)
    reciprocal_rank = next((1.0 / index for index, hit in enumerate(hits, 1) if hit), 0.0)
    dcg = sum(hit / log2(index + 1) for index, hit in enumerate(hits, 1))
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / log2(index + 1) for index in range(1, ideal_hits + 1))
    return {
        "status": "EVALUABLE",
        "k": k,
        "relevant_count": len(relevant),
        "retrieved_count": len(top),
        "relevant_retrieved": hit_count,
        "precision_at_k": hit_count / len(top) if top else 0.0,
        "recall_at_k": hit_count / len(relevant),
        "mrr": reciprocal_rank,
        "ndcg_at_k": dcg / idcg if idcg else 0.0,
        "recall_at_k_wilson_95": wilson_interval(hit_count, len(relevant)),
    }


def classification_metrics(
    gold: Sequence[str] | None,
    predicted: Sequence[str],
    *,
    labels: Sequence[str],
) -> dict[str, object]:
    """Compute accuracy and per-class/macro precision, recall, and F1."""
    if gold is None:
        return {"status": "NOT_EVALUABLE", "reason": "expert outcome labels are unannotated"}
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted sequences must have equal length")
    if not gold:
        return {"status": "NOT_EVALUABLE", "reason": "no annotated cases"}
    label_order = list(dict.fromkeys(str(label) for label in labels))
    unknown = (set(gold) | set(predicted)) - set(label_order)
    if unknown:
        raise ValueError("unknown classification labels: " + ", ".join(sorted(unknown)))
    support = Counter(gold)
    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for label in label_order:
        tp = sum(1 for actual, guess in zip(gold, predicted) if actual == label and guess == label)
        fp = sum(1 for actual, guess in zip(gold, predicted) if actual != label and guess == label)
        fn = sum(1 for actual, guess in zip(gold, predicted) if actual == label and guess != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support[label]}
        f1_values.append(f1)
    correct = sum(1 for actual, guess in zip(gold, predicted) if actual == guess)
    return {
        "status": "EVALUABLE",
        "n": len(gold),
        "accuracy": correct / len(gold),
        "accuracy_wilson_95": wilson_interval(correct, len(gold)),
        "macro_f1": sum(f1_values) / len(f1_values) if f1_values else 0.0,
        "per_class": per_class,
    }


def abstention_metrics(
    gold: Sequence[str] | None,
    predicted: Sequence[str],
    *,
    approved_label: str = "SUPPORTED",
    abstention_labels: Sequence[str] = ("ABSTAIN", "INSUFFICIENT_EVIDENCE", "NOT_EVALUABLE"),
) -> dict[str, object]:
    """Measure abstention accuracy and false-approval rate on labeled cases."""
    if gold is None:
        return {"status": "NOT_EVALUABLE", "reason": "expert outcome labels are unannotated"}
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted sequences must have equal length")
    if not gold:
        return {"status": "NOT_EVALUABLE", "reason": "no annotated cases"}
    abstain = set(abstention_labels)
    non_approval = [i for i, value in enumerate(gold) if value != approved_label]
    false_approvals = sum(1 for i in non_approval if predicted[i] == approved_label)
    abstain_cases = [i for i, value in enumerate(gold) if value in abstain]
    correct_abstentions = sum(1 for i in abstain_cases if predicted[i] in abstain)
    return {
        "status": "EVALUABLE",
        "false_approval_rate": false_approvals / len(non_approval) if non_approval else None,
        "false_approvals": false_approvals,
        "non_approved_gold_cases": len(non_approval),
        "abstention_accuracy": correct_abstentions / len(abstain_cases) if abstain_cases else None,
        "correct_abstentions": correct_abstentions,
        "gold_abstention_cases": len(abstain_cases),
    }


def operational_outcome_metrics(
    *,
    expected_abstention: Sequence[bool] | None,
    predicted_abstention: Sequence[bool],
    answered: Sequence[bool],
    technical_failure: Sequence[bool],
) -> dict[str, object]:
    """Score execution behavior with explicit, separately reported denominators.

    Abstention recall is conditioned on gold cases marked as requiring abstention;
    over-abstention is conditioned on gold cases marked as answerable. Coverage is
    the fraction of selected predictions containing a non-empty answer. Technical
    failure rate is the fraction of selected executions with a recorded stage error.
    """
    n = len(predicted_abstention)
    attempts = len(answered)
    if len(technical_failure) != attempts:
        raise ValueError("answer and technical-failure sequences must have equal length")
    if expected_abstention is not None and len(expected_abstention) != n:
        raise ValueError("gold abstention labels must match predictions")
    gold_yes = [i for i, value in enumerate(expected_abstention or ()) if value is True]
    gold_no = [i for i, value in enumerate(expected_abstention or ()) if value is False]
    appropriate_hits = sum(bool(predicted_abstention[i]) for i in gold_yes)
    over_abstentions = sum(bool(predicted_abstention[i]) for i in gold_no)
    return {
        "appropriate_abstention_recall": {
            "status": "EVALUABLE" if expected_abstention is not None and gold_yes else "NOT_EVALUABLE",
            "value": appropriate_hits / len(gold_yes) if gold_yes else None,
            "numerator": appropriate_hits, "denominator": len(gold_yes),
            "denominator_definition": "cases with expected_abstention_appropriate=true",
        },
        "over_abstention_rate": {
            "status": "EVALUABLE" if expected_abstention is not None and gold_no else "NOT_EVALUABLE",
            "value": over_abstentions / len(gold_no) if gold_no else None,
            "numerator": over_abstentions, "denominator": len(gold_no),
            "denominator_definition": "cases with expected_abstention_appropriate=false",
        },
        "answer_coverage": {
            "status": "EVALUABLE" if attempts else "NOT_EVALUABLE",
            "value": sum(bool(value) for value in answered) / attempts if attempts else None,
            "numerator": sum(bool(value) for value in answered), "denominator": attempts,
            "denominator_definition": "all selected execution attempts",
        },
        "technical_failure_rate": {
            "status": "EVALUABLE" if attempts else "NOT_EVALUABLE",
            "value": sum(bool(value) for value in technical_failure) / attempts if attempts else None,
            "numerator": sum(bool(value) for value in technical_failure), "denominator": attempts,
            "denominator_definition": "all selected execution attempts",
        },
    }


def false_administrative_approval_metrics(
    gold: Sequence[str] | None,
    predicted: Sequence[str],
    *,
    approved_decisions: Sequence[str] = ("APPROVED", "APPROVED_WITH_LIMITATIONS"),
) -> dict[str, object]:
    """False approval among explicitly labeled, non-approved administrative cases."""
    if gold is None:
        return {"status": "NOT_EVALUABLE", "reason": "administrative decision labels are unannotated"}
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted sequences must have equal length")
    approved = set(approved_decisions)
    eligible = [i for i, value in enumerate(gold) if value not in approved and value != "NOT_EVALUABLE"]
    false_approvals = sum(1 for i in eligible if predicted[i] in approved)
    return {
        "status": "EVALUABLE" if eligible else "NOT_EVALUABLE",
        "false_administrative_approval_rate": false_approvals / len(eligible) if eligible else None,
        "false_administrative_approvals": false_approvals,
        "gold_non_approved_administrative_cases": len(eligible),
        "denominator_definition": "expert-labeled cases whose expected administrative decision is an explicit non-approved disposition (excluding NOT_EVALUABLE)",
    }


def operational_answer_metrics(
    *,
    question: str,
    answer: str,
    compound_formula: str | None,
    evidence_retrieved: bool,
    evidence_relevant: bool | None,
    technical_failure: bool,
    scientific_abstention: bool,
    answer_approved: bool,
) -> dict[str, Any]:
    """Separate response presence, objective information checks, and human judgments.

    Molecular-formula questions have a narrow structured-field check. Other
    scientific question-answer correctness remains NOT_EVALUABLE unless a
    future task-specific objective validator is defined.
    """
    generated = bool(str(answer or "").strip())
    low_question = (question or "").casefold()
    if "molecular formula" in low_question or "chemical formula" in low_question:
        formula = str(compound_formula or "").strip()
        present = bool(formula and re.search(rf"(?<![A-Za-z0-9]){re.escape(formula)}(?![A-Za-z0-9])", answer or "", re.I))
        requested = {"value": present, "status": "OBJECTIVELY_CHECKED",
                     "reason": "Requested molecular formula must exist in the retrieved structured identity field and response."}
        answered = {"value": present, "status": "OBJECTIVELY_CHECKED"}
    elif not generated:
        requested = {"value": False, "status": "NO_RESPONSE"}
        answered = {"value": False, "status": "NO_RESPONSE"}
    else:
        requested = {"value": None, "status": "NOT_EVALUABLE",
                     "reason": "No objective task-specific validator is defined for this question."}
        answered = {"value": None, "status": "NOT_EVALUABLE",
                    "reason": "Scientific question completion requires human or validated task-specific review."}
    return {
        "response_generated": {"value": generated, "status": "DESCRIPTIVE"},
        "requested_information_present": requested,
        "question_answered": answered,
        "evidence_retrieved": {"value": bool(evidence_retrieved), "status": "DESCRIPTIVE"},
        "evidence_relevant": {
            "value": evidence_relevant,
            "status": "OBJECTIVELY_CHECKED" if evidence_relevant is not None else "NOT_EVALUABLE",
        },
        "technical_failure": {"value": bool(technical_failure), "status": "DESCRIPTIVE"},
        "scientific_abstention": {"value": bool(scientific_abstention), "status": "DESCRIPTIVE"},
        "answer_approved": {"value": bool(answer_approved), "status": "DESCRIPTIVE"},
    }
