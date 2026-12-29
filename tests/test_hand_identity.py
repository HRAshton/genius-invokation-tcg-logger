import copy
import unittest

from gil_replay.hand_identity import (
    aggregate_action_hand_observations,
    reconcile_action_hand,
    resolve_new_action_identities,
)


def candidate(identity, confidence):
    return {"entity_id": identity, "entity_kind": "card", "name_en": identity,
            "distance": 4, "confidence": confidence, "view_votes": 2}


class HandIdentityTests(unittest.TestCase):
    def test_temporal_consensus_without_mutating_inputs(self):
        observations = [[{"slot": 0, "candidates": [candidate("a", .94), candidate("b", .80)]}]
                        for _ in range(2)]
        original = copy.deepcopy(observations)
        aggregate = aggregate_action_hand_observations(observations)
        result = resolve_new_action_identities(aggregate, samples=2, revision="pinned")
        self.assertEqual(result[0]["match"]["entity_id"], "a")
        self.assertEqual(result[0]["match"]["catalog_revision"], "pinned")
        self.assertEqual(observations, original)

    def test_global_reconciliation_keeps_prior_state_immutable(self):
        player = {"visible_hand": [{"slot": 0, "visual_hash": "0" * 16,
                                    "match": {"entity_id": "a", "name_en": "A"}}]}
        cards = [{"slot": 0, "visual_hash": "0" * 16,
                  "candidates": [candidate("a", .94), candidate("b", .91)]}]
        original = copy.deepcopy((player, cards))
        result = reconcile_action_hand(cards, player=player, events=[], observer_id="p",
                                       revision="pinned", at_ms=1000)
        self.assertEqual(result[0]["match"]["entity_id"], "a")
        self.assertEqual((player, cards), original)
        self.assertEqual(reconcile_action_hand(cards, player={"visible_hand": []},
                                              events=[], observer_id="p",
                                              revision="", at_ms=1000), cards)
