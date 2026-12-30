"""Synthetic contract tests for contextual observation fusion."""
import unittest

from gil_replay.combat_fusion import (
    CombatEvidence,
    EvidenceFusion,
    describe_counter_change,
    describe_health_change,
)


class CombatFusionTests(unittest.TestCase):
    def test_health_changes_do_not_claim_cause(self):
        self.assertEqual(describe_health_change(7, 6), {
            "classification": "observed_hp_decrease", "previous_hp": 7,
            "observed_hp": 6, "net_change": -1, "cause": None,
        })
        self.assertEqual(describe_health_change(4, 7)["classification"], "observed_hp_increase")
        self.assertEqual(describe_health_change(0, 3)["classification"], "observed_recovery")
        for before, after in ((None, 0), (0, None), (2, 2), (-1, 4), (True, 4)):
            self.assertIsNone(describe_health_change(before, after))

    def test_counter_unknown_is_not_removal(self):
        self.assertEqual(describe_counter_change(2, 0)["net_change"], -2)
        self.assertIsNone(describe_counter_change(2, None))
        self.assertIsNone(describe_counter_change(None, 0))
        self.assertIsNone(describe_counter_change(1, 1))

    def test_only_explicit_same_target_preceding_evidence_is_context(self):
        fusion = EvidenceFusion(window_ms=500)
        target = ("them", "them.character_1")
        field = CombatEvidence("obs-0001", 100, "field", target)
        panel = CombatEvidence("obs-0002", 200, "panel", target)
        for item in (
            panel, field, field,
            CombatEvidence("obs-0003", 210, "skill"),
            CombatEvidence("obs-0004", 220, "shield", ("them", "them.character_2")),
            CombatEvidence("obs-0005", 700, "reaction", target),
        ):
            fusion.remember(item)
        self.assertEqual(fusion.context_for(300, target), (field, panel))
        self.assertEqual(fusion.context_for(600, target, exclude_id="obs-0002"), (field,))
        self.assertEqual(fusion.context_for(700, target)[0].observation_id, "obs-0002")
        fusion.reset()
        self.assertEqual(fusion.context_for(300, target), ())

    def test_bounded_and_conflicting_references(self):
        fusion = EvidenceFusion(window_ms=100, capacity=1)
        target = ("us", "us.character_1")
        fusion.remember(CombatEvidence("one", 10, "shield", target))
        with self.assertRaises(ValueError):
            fusion.remember(CombatEvidence("one", 11, "shield", target))
        fusion.remember(CombatEvidence("two", 20, "charges", target))
        self.assertEqual([r.observation_id for r in fusion.context_for(20, target)], ["two"])
        with self.assertRaises(ValueError):
            EvidenceFusion(window_ms=-1)
        with self.assertRaises(ValueError):
            fusion.remember(CombatEvidence("", 1, "field"))
