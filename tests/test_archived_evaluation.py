import unittest
from fractions import Fraction

from data.evaluation.archived.packets import archived_events, build_requests, cutoffs
from data.evaluation.archived.results import ARMS, JUDGES, holm, matched_comparison, sign_flip_p


class ArchivedResultsTests(unittest.TestCase):
    def test_exact_p_keeps_replicates_at_thread_level(self):
        self.assertEqual(sign_flip_p([Fraction(3, 2), Fraction(1, 2)]), 0.5)
        self.assertEqual(sign_flip_p([2, -1]), 1)
        self.assertEqual(holm({"A": 0.01, "B": 0.03, "C": 0.04}),
                         {"A": 0.03, "B": 0.06, "C": 0.06})

    def test_matched_comparison_weights_threads_and_excludes_fallbacks(self):
        scores = {}
        for thread, repeats, score in (("short", 1, 70), ("long", 2, 30)):
            for rep in range(repeats):
                for arm in ARMS:
                    scores[thread, arm, rep] = {
                        judge: {"scope": "original", "score": score + (arm == "sft_a")}
                        for judge in JUDGES
                    }
        scores["short", "sft_b", 1] = {
            judge: {"scope": "authorized_text_fallback", "score": 100} for judge in JUDGES
        }
        result = matched_comparison(scores)
        self.assertEqual((result["threads"], result["runs_per_arm"]), (2, 3))
        self.assertEqual(result["by_arm"]["baseline"][JUDGES[0]]["mean"], 50)
        self.assertEqual(result["by_arm"]["sft_a"][JUDGES[0]]["delta_vs_baseline"], 1)


class ArchivedPacketTests(unittest.TestCase):
    @staticmethod
    def rollout(arm, rep):
        return {"scenario_id": "S1", "arm": arm, "replicate": rep, "stop_reason": "agent_incomplete",
                "n_agent_turns": 1, "n_agent_complete": 0,
                "turns": [{"type": "agent", "index": 1, "status": "incomplete",
                           "attempts": [{"attempted_tool_calls": [{"arguments": "private arguments"}],
                                         "visible_preamble": "I will check the supplied evidence."}]}]}

    def test_harness_evidence_omits_tool_arguments(self):
        row = self.rollout("baseline", 0)
        events = list(archived_events(row))
        self.assertEqual([event["role"] for _, event in events], ["assistant", "harness", "harness"])
        self.assertNotIn("private arguments", str(events))
        self.assertIsNone(cutoffs(row, "progress")["second"])

    def test_blind_packets_reuse_identical_checkpoints(self):
        scenarios = {"S1": {"scenario_id": "S1", "source": "swe-chat",
                            "prefix_messages": [{"role": "user", "content": "Check the evidence.",
                                                 "model_arm": "sft_b"}]}}
        rows = [self.rollout(arm, rep) for arm in ARMS for rep in (0, 1)]
        requests, manifest = build_requests(scenarios, rows, "progress", {})
        self.assertEqual(len(requests), 20)
        self.assertEqual(len(manifest), 60)
        self.assertNotIn("sft_b", str(requests))
        self.assertTrue(all(row["call_status"] == "not_reached"
                            for row in manifest if row["checkpoint"] == "second"))

    def test_first_cutoff_omits_subsequent_user_feedback(self):
        row = self.rollout("baseline", 0)
        row.update(n_agent_turns=2, n_agent_complete=2)
        row["turns"] = [
            {"type": "agent", "index": 1, "status": "complete", "text": "First reply."},
            {"type": "user", "index": 1, "status": "accepted", "text": "Feedback."},
            {"type": "agent", "index": 2, "status": "complete", "text": "Second reply."},
        ]
        clips = cutoffs(row, "progress")
        self.assertEqual([x["content"] for x in clips["first"]], ["First reply."])
        self.assertEqual([x["content"] for x in clips["second"]],
                         ["First reply.", "Feedback.", "Second reply."])
