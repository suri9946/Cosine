"""The lexical re-ranker orders candidates; it must never change what they are."""
import unittest

from agents.evidence_ranker import RANKER_VERSION, focus_terms_from_context, lexical_relevance

QUESTION = "Adding a fluorine group to aspirin improves anti-inflammatory activity"
DIRECT = "Fluorinated aspirin derivatives showed increased anti-inflammatory activity in a murine model."
MECHANISM = "Aspirin inhibits cyclooxygenase and reduces prostaglandin synthesis."
UNRELATED = "This study enrolled adult patients and recorded outcomes weekly in several clinics."


class LexicalRelevanceTests(unittest.TestCase):
    def setUp(self):
        self.focus = focus_terms_from_context(["aspirin"], ["anti-inflammatory activity"], "fluorination")

    def score(self, docs):
        return lexical_relevance(QUESTION, docs, focus_terms=self.focus)

    def test_on_topic_record_outranks_background_and_unrelated(self):
        scores = self.score({"direct": DIRECT, "mechanism": MECHANISM, "unrelated": UNRELATED})
        self.assertGreater(scores["direct"], scores["mechanism"])
        self.assertGreater(scores["mechanism"], scores["unrelated"])

    def test_scores_are_bounded(self):
        for value in self.score({"a": DIRECT, "b": UNRELATED}).values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_deterministic_across_repeated_calls(self):
        docs = {"a": DIRECT, "b": MECHANISM, "c": UNRELATED}
        self.assertEqual(self.score(docs), self.score(docs))

    def test_empty_and_degenerate_input_is_safe(self):
        self.assertEqual(lexical_relevance(QUESTION, {}), {})
        self.assertEqual(lexical_relevance("", {"a": DIRECT}), {"a": 0.0})
        self.assertEqual(lexical_relevance(QUESTION, {"a": ""}), {"a": 0.0})
        # Stop words only: no usable vocabulary, so the caller's order is left alone.
        self.assertEqual(lexical_relevance("the and of", {"a": "the and of"}), {"a": 0.0})

    def test_every_record_is_scored_and_none_dropped(self):
        docs = {"a": DIRECT, "b": MECHANISM, "c": UNRELATED, "d": "Unrelated chemistry of titanium alloys."}
        self.assertEqual(set(self.score(docs)), set(docs))

    def test_focus_terms_are_optional(self):
        scores = lexical_relevance(QUESTION, {"a": DIRECT, "b": UNRELATED})
        self.assertGreater(scores["a"], scores["b"])

    def test_focus_terms_builder_skips_blanks(self):
        self.assertEqual(focus_terms_from_context(["aspirin", "  "], [""], None), ["aspirin"])
        self.assertIn("fluorination", focus_terms_from_context([], [], "fluorination"))

    def test_version_is_recorded(self):
        self.assertTrue(RANKER_VERSION.startswith("agent1_lexical_reranker"))


class RankingDoesNotPromoteRecords(unittest.TestCase):
    """Category remains the primary sort key, so re-ranking cannot upgrade weak evidence."""

    def test_category_still_dominates_similarity(self):
        from agents.agent1_coverage import QueryContext
        from agents.agent1_research_agent import ToolUsingResearchAgent
        from agents.retrieval.source_record import make_source_record

        def record(title, content, category):
            return make_source_record(provider="pubmed", source_url="https://example.test/" + title,
                                      title=title, content=content, compound_name="aspirin",
                                      run_id="r1", relevance_category=category)

        # The mention-only record is the better lexical match; it must still rank below direct evidence.
        records = [
            record("mention", DIRECT, "COMPOUND_MENTION_ONLY"),
            record("direct", MECHANISM, "EXACT_DIRECT_EVIDENCE"),
        ]
        ctx = QueryContext(question=QUESTION, compounds=("aspirin",))
        ranked = ToolUsingResearchAgent._rank(records, ctx)
        self.assertEqual(ranked[0].relevance_category, "EXACT_DIRECT_EVIDENCE")
        self.assertEqual(len(ranked), len(records))


if __name__ == "__main__":
    unittest.main()
