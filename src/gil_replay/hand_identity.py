"""Pure hand-identity consensus and reconciliation for the recorder.

Inputs are observed cards, known replay state, and recent event evidence.
Thresholds and recognition semantics are unchanged; no ledger is mutated.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .visual_identity import hamming_distance

_HAND_STATE_CONTINUITY_WINDOW_MS = 20_000


def aggregate_action_hand_observations(observations: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Aggregate catalog rankings without treating rank jitter as geometry jitter."""
    if not observations:
        return []
    latest = [dict(card) for card in observations[-1]]
    observations_by_slot: dict[int, list[dict[str, Any]]] = {}
    for observation in observations:
        for card in observation:
            observations_by_slot.setdefault(int(card.get("slot", -1)), []).append(card)

    for card in latest:
        slot = int(card.get("slot", -1))
        candidate_stats: dict[str, dict[str, Any]] = {}
        for observed in observations_by_slot.get(slot, []):
            candidates = list(observed.get("candidates", []))
            for rank, candidate in enumerate(candidates):
                entity_id = str(candidate.get("entity_id", ""))
                if not entity_id:
                    continue
                stats = candidate_stats.setdefault(
                    entity_id,
                    {
                        "candidate": dict(candidate),
                        "votes": 0,
                        "top_votes": 0,
                        "rank_score": 0,
                        "rank_total": 0,
                        "confidences": [],
                        "view_votes": 0,
                    },
                )
                stats["votes"] += 1
                stats["top_votes"] += int(rank == 0)
                stats["rank_score"] += len(candidates) - rank
                stats["rank_total"] += rank
                stats["confidences"].append(float(candidate.get("confidence", 0.0)))
                stats["view_votes"] = max(
                    int(stats["view_votes"]),
                    int(candidate.get("view_votes", 0)),
                )
                if float(candidate.get("confidence", 0.0)) > float(
                    stats["candidate"].get("confidence", 0.0)
                ):
                    stats["candidate"] = dict(candidate)

        ordered = sorted(
            candidate_stats.values(),
            key=lambda stats: (
                int(stats["votes"]),
                int(stats["top_votes"]),
                int(stats["rank_score"]),
                sum(stats["confidences"]) / len(stats["confidences"]),
                str(stats["candidate"].get("entity_id", "")),
            ),
            reverse=True,
        )
        aggregated: list[dict[str, Any]] = []
        for stats in ordered:
            candidate = dict(stats["candidate"])
            candidate["confidence"] = sum(stats["confidences"]) / len(stats["confidences"])
            candidate["temporal_votes"] = int(stats["votes"])
            candidate["temporal_top_votes"] = int(stats["top_votes"])
            candidate["temporal_average_rank"] = float(stats["rank_total"]) / int(
                stats["votes"]
            )
            candidate["view_votes"] = int(stats["view_votes"])
            aggregated.append(candidate)
        card["candidates"] = aggregated
    return latest

def reconcile_action_hand(
    cards: list[dict[str, Any]],
    *,
    player: dict[str, Any],
    events: list[dict[str, Any]],
    observer_id: str,
    revision: str,
    at_ms: int,
) -> list[dict[str, Any]]:
    """Globally assign prior identities to partial, ordered hand artwork."""
    known_cards = [
        card
        for card in player.get("visible_hand", [])
        if isinstance(card, dict) and card.get("match", {}).get("entity_id")
    ]
    result = [dict(card) for card in cards]
    if not known_cards or not result:
        return result

    # A private dummy column per known card allows stale identities to be
    # dropped instead of forcing every old name onto an unrelated crop.
    dummy_score = 0.28
    scores = np.full(
        (len(known_cards), len(result) + len(known_cards)),
        dummy_score,
        dtype=np.float64,
    )
    candidate_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    old_span = max(1, len(known_cards) - 1)
    new_span = max(1, len(result) - 1)
    for old_index, known in enumerate(known_cards):
        known_match = known.get("match", {})
        entity_id = str(known_match.get("entity_id", ""))
        old_hash = str(known.get("visual_hash", ""))
        for new_index, observed in enumerate(result):
            candidates = list(observed.get("candidates", []))
            candidate = next(
                (item for item in candidates if str(item.get("entity_id", "")) == entity_id),
                None,
            )
            if candidate is None:
                scores[old_index, new_index] = -1.0
                continue
            rank = candidates.index(candidate)
            confidence = float(candidate.get("confidence", 0.0))
            catalog_score = max(0.0, confidence - 0.75) * 3.0
            rank_bonus = max(0.0, 0.06 - 0.005 * rank)
            position_delta = abs(old_index / old_span - new_index / new_span)
            position_bonus = 0.08 * max(0.0, 1.0 - position_delta)
            hash_bonus = 0.0
            new_hash = str(observed.get("visual_hash", ""))
            try:
                distance = hamming_distance(old_hash, new_hash)
            except ValueError:
                distance = 64
            if distance <= 28:
                hash_bonus = 0.25 * (28 - distance) / 28
            scores[old_index, new_index] = (
                catalog_score + rank_bonus + position_bonus + hash_bonus
            )
            candidate_by_pair[(old_index, new_index)] = candidate

    rows, columns = linear_sum_assignment(-scores)
    assigned_old: set[int] = set()
    assigned_new: set[int] = set()
    for old_index, new_index in zip(rows.tolist(), columns.tolist(), strict=True):
        if new_index >= len(result) or scores[old_index, new_index] <= dummy_score:
            continue
        candidate = candidate_by_pair[(old_index, new_index)]
        assigned_old.add(old_index)
        assigned_new.add(new_index)
        result[new_index]["match"] = {
            "entity_id": str(candidate["entity_id"]),
            "entity_kind": str(candidate["entity_kind"]),
            "name_en": str(candidate["name_en"]),
            "distance": int(candidate["distance"]),
            "confidence": float(candidate["confidence"]),
            "catalog_revision": str(
                candidate.get(
                    "catalog_revision",
                    revision,
                )
            ),
            "resolution": "global_known_hand_assignment",
            "assignment_score": round(float(scores[old_index, new_index]), 6),
        }

    # Immediately after a confirmed local removal, an unchanged visible
    # count represents the same identity multiset. Carry only that exact
    # state across noisy crops; a draw or a different count invalidates it.
    latest_hand_transition = next(
        (
            event
            for event in reversed(events)
            if int(event["at_ms"]) <= at_ms
            and event.get("actor") == observer_id
            and event.get("kind") in {"card_played", "card_tuned", "cards_drawn"}
        ),
        None,
    )
    continuity_is_credible = (
        len(result) == len(known_cards)
        and latest_hand_transition is not None
        and latest_hand_transition["kind"] in {"card_played", "card_tuned"}
        and 0
        <= at_ms - int(latest_hand_transition["at_ms"])
        <= _HAND_STATE_CONTINUITY_WINDOW_MS
    )
    if continuity_is_credible:
        remaining_old = [
            index for index in range(len(known_cards)) if index not in assigned_old
        ]
        remaining_new = [index for index in range(len(result)) if index not in assigned_new]
        if remaining_old:
            continuity_scores = np.asarray(
                [
                    [
                        abs(old_index / old_span - new_index / new_span)
                        for new_index in remaining_new
                    ]
                    for old_index in remaining_old
                ],
                dtype=np.float64,
            )
            continuity_rows, continuity_columns = linear_sum_assignment(continuity_scores)
            for row, column in zip(
                continuity_rows.tolist(),
                continuity_columns.tolist(),
                strict=True,
            ):
                old_index = remaining_old[row]
                new_index = remaining_new[column]
                previous_match = dict(known_cards[old_index]["match"])
                previous_match["resolution"] = "stable_hand_state_continuity"
                result[new_index]["match"] = previous_match
    return result

def resolve_new_action_identities(
    cards: list[dict[str, Any]],
    *,
    samples: int,
    revision: str,
) -> list[dict[str, Any]]:
    """Confirm newly visible cards based on evidence strength and sample count.

    With 2+ samples: allow identification at standard confidence thresholds.
    With 1 sample: only identify if confidence is very high (0.85+) and margin is strong (0.02+).
    """
    result = [dict(card) for card in cards]
    unresolved = [card for card in result if not card.get("match", {}).get("entity_id")]
    top_counts: dict[str, int] = {}
    for card in unresolved:
        candidates = list(card.get("candidates", []))
        if candidates:
            entity_id = str(candidates[0].get("entity_id", ""))
            if entity_id:
                top_counts[entity_id] = top_counts.get(entity_id, 0) + 1
    asserted_counts: dict[str, int] = {}
    for card in result:
        entity_id = str(card.get("match", {}).get("entity_id", ""))
        if entity_id:
            asserted_counts[entity_id] = asserted_counts.get(entity_id, 0) + 1
    for card in result:
        if card.get("match", {}).get("entity_id"):
            continue
        candidates = list(card.get("candidates", []))
        if len(candidates) < 2:
            continue
        best, second = candidates[:2]
        confidence = float(best.get("confidence", 0.0))
        margin = confidence - float(second.get("confidence", 0.0))
        entity_id = str(best.get("entity_id", ""))
        collision = top_counts.get(entity_id, 0) > 1

        # Stricter requirements for single-sample identifications
        if samples < 2:
            if confidence < 0.76 or margin < 0.0001 or asserted_counts.get(entity_id, 0) >= 2:
                continue
        else:
            if (
                confidence < 0.76
                or margin < 0.008
                or int(best.get("view_votes", 0)) < 2
                or int(best.get("temporal_votes", samples)) < 2
                or float(best.get("temporal_average_rank", 0.0)) > 1.0
                or asserted_counts.get(entity_id, 0) >= 2
                or (collision and (confidence < 0.86 or margin < 0.025))
            ):
                continue

        card["match"] = {
            "entity_id": entity_id,
            "entity_kind": str(best["entity_kind"]),
            "name_en": str(best["name_en"]),
            "distance": int(best["distance"]),
            "confidence": confidence,
            "catalog_revision": str(best.get("catalog_revision", revision)),
            "resolution": "temporal_multiview_action_consensus",
            "samples": samples,
            "margin": round(margin, 6),
        }
        asserted_counts[entity_id] = asserted_counts.get(entity_id, 0) + 1
    return result
