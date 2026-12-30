"""Frame-level screen recognition and geometry tracking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .action_banners import observe_action_banner
from .action_ui import (
    ActionControl,
    OpponentFieldStability,
    TransitionBand,
    TransitionHint,
    classify_transition,
    observe_action_controls,
    observe_transition_band,
)
from .battle import BattleCounterDetector
from .catalog import CardCatalog
from .character_item_vision import ItemZone
from .character_tracking import CharacterFact
from .character_vision import UNKNOWN_CAPACITIES, observe_character_frame
from .combat_cues import CombatCueSpec
from .observation_pipeline import AuraProfiles, ExtendedFrame, observe_extended
from .observation_profile import ObservationProfile
from .opponent_row import OpponentRow
from .presence import (
    active_content_bounds,
    detect_tcg_presence,
    normalize_viewport,
    presence_as_dict,
    uses_tall_layout,
)
from .recognition import (
    detect_action_hand_count,
    detect_card_presentation,
    detect_elemental_tuning,
    detect_starting_hand_layout,
    observe_action_hand,
    observe_character_roster,
    observe_starting_hand,
)
from .vision import (
    PhaseTemplateDetector,
    detect_card_candidates,
    detect_dice,
    detect_field_dice,
    detect_language_neutral_phase,
    detect_mulligan,
    detect_reward_victory,
    unzoom_to_reference,
)
from .visual_identity import CatalogVisualMatcher


@dataclass(frozen=True)
class FrameAnalysis:
    at_ms: int
    presence: dict[str, Any]
    phase: str | None
    phase_score: float
    details: dict[str, Any]
    battle_counter: dict[str, Any] | None = None
    field_dice: dict[str, Any] | None = None
    card_presentation: dict[str, Any] | None = None
    character_roster: list[dict[str, Any]] | None = None
    action_hand: list[dict[str, Any]] | None = None
    action_hand_count: dict[str, Any] | None = None
    elemental_tuning: dict[str, Any] | None = None
    action_banner: dict[str, Any] | None = None
    spatial: dict[str, Any] | None = None
    character_state: tuple[CharacterFact, ...] = ()
    action_controls: tuple[ActionControl, ...] = ()
    transition_band: TransitionBand | None = None
    transition_hint: TransitionHint | None = None
    opponent_row: OpponentRow | None = None
    extended: ExtendedFrame = ExtendedFrame()


class StreamFrameAnalyzer:
    def __init__(self, catalog: CardCatalog | None = None, *, spatial: bool = False,
                 item_zones: tuple[ItemZone, ...] = (),
                 observation_profile: ObservationProfile | None = None,
                 aura_profiles: AuraProfiles | None = None,
                 combat_cues: tuple[CombatCueSpec, ...] = ()):
        self.spatial = spatial
        self.item_zones = item_zones
        self.observation_profile = observation_profile
        self.aura_profiles = aura_profiles
        self.combat_cues = combat_cues
        self.phase_detector = PhaseTemplateDetector()
        self.battle_detector = BattleCounterDetector()
        self.visual_matcher = CatalogVisualMatcher(catalog) if catalog is not None else None
        self.crop_zoom: tuple[float, float] | None = None
        self.next_battle_check_ms = 0
        self.next_roster_check_ms = 0
        self.next_hand_check_ms = 0
        self.expected_hand_count: int | None = 5
        self.character_energy_capacities = UNKNOWN_CAPACITIES
        self.opponent_energy_capacities = UNKNOWN_CAPACITIES
        self.variable_opponent_layout = False
        self._starting_hand_grace_until_ms = 0
        self._post_mulligan_candidate: tuple[str, ...] | None = None
        self._post_mulligan_candidate_count = 0
        self._tall_roster_ready = False
        self._opponent_field = OpponentFieldStability()

    def reset_geometry(self) -> None:
        self.crop_zoom = None
        self.next_battle_check_ms = 0
        self.next_roster_check_ms = 0
        self.next_hand_check_ms = 0
        self.expected_hand_count = 5
        self.character_energy_capacities = UNKNOWN_CAPACITIES
        self.opponent_energy_capacities = UNKNOWN_CAPACITIES
        self.variable_opponent_layout = False
        self._starting_hand_grace_until_ms = 0
        self._post_mulligan_candidate = None
        self._post_mulligan_candidate_count = 0
        self._tall_roster_ready = False
        self._opponent_field.reset()

    def analyze(self, at_ms: int, frame: np.ndarray) -> FrameAnalysis:
        presence = detect_tcg_presence(frame)
        content_bounds = active_content_bounds(frame)
        tall_layout = uses_tall_layout(frame, content_bounds=content_bounds)
        # Result screens can cover the teal field completely, so phase
        # recognition must still run while presence is near zero.
        normalized = normalize_viewport(
            frame,
            presence.viewport,
            content_bounds=content_bounds,
        )
        canonical = (
            unzoom_to_reference(normalized, self.crop_zoom) if self.crop_zoom else normalized
        )
        phase, phase_score, _ = self.phase_detector.detect(canonical)
        reward_victory_score = detect_reward_victory(canonical)
        if reward_victory_score >= 0.70 and reward_victory_score > phase_score:
            phase, phase_score = "victory", reward_victory_score
        if phase is None and presence.score >= 0.65 and tall_layout:
            phase, phase_score = detect_language_neutral_phase(canonical)
        if phase is None and presence.score >= 0.65:
            recovered_phase, recovered_score, zoom = self.phase_detector.detect_centered_crop(
                normalized
            )
            if recovered_phase is not None and zoom is not None:
                phase, phase_score = recovered_phase, recovered_score
                self.crop_zoom = zoom
                canonical = unzoom_to_reference(normalized, zoom)
        elif phase is not None and self.crop_zoom is None:
            self.crop_zoom = (1.0, 1.0)
        if tall_layout and phase in {"action_phase", "localized_phase_banner"}:
            self._tall_roster_ready = True
        details: dict[str, Any] = {}
        if phase == "starting_hand":
            self._starting_hand_grace_until_ms = max(
                self._starting_hand_grace_until_ms,
                at_ms + 7000,
            )
            details = detect_mulligan(canonical)
            details["hand_cards"] = observe_starting_hand(canonical, self.visual_matcher)
        elif (
            phase is None
            and self.visual_matcher is not None
            and at_ms <= self._starting_hand_grace_until_ms
            and presence.score >= 0.65
        ):
            post_layout = detect_starting_hand_layout(normalized)
            post_cards = observe_starting_hand(normalized, self.visual_matcher)
            top_candidates = [
                list(card.get("candidates", []))[0] for card in post_cards if card.get("candidates")
            ]
            fingerprint = tuple(str(candidate["entity_id"]) for candidate in top_candidates)
            if fingerprint == self._post_mulligan_candidate:
                self._post_mulligan_candidate_count += 1
            else:
                self._post_mulligan_candidate = fingerprint
                self._post_mulligan_candidate_count = 1
            if (
                post_layout is not None
                and len(fingerprint) == 5
                and self._post_mulligan_candidate_count >= 2
                and min(float(candidate.get("confidence", 0.0)) for candidate in top_candidates)
                >= 0.77
            ):
                phase = "starting_hand"
                phase_score = 0.70
                canonical = normalized
                details = detect_mulligan(canonical)
                details["hand_cards"] = post_cards
                details["hand_stage"] = "post_mulligan"
                details["post_mulligan_layout"] = post_layout
        elif phase in {"reroll", "roll_result"}:
            details = detect_dice(canonical, include_selection=phase == "reroll")
        elif phase == "action_phase":
            details = detect_card_candidates(canonical)
        field_dice: dict[str, Any] | None = None
        if presence.score >= 0.65 and phase not in {
            "starting_hand",
            "reroll",
            "roll_result",
            "victory",
        }:
            field_dice = detect_field_dice(canonical)
            if not field_dice["valid_layout"]:
                field_dice = None
        battle_counter: dict[str, Any] | None = None
        if at_ms >= self.next_battle_check_ms and presence.score >= 0.40:
            self.next_battle_check_ms = at_ms + 2000
            detected_counter = self.battle_detector.detect(canonical)
            if detected_counter is not None:
                battle_counter = {
                    "index": detected_counter.index,
                    "total": detected_counter.total,
                    "confidence": detected_counter.confidence,
                    "text": detected_counter.text,
                    "method": detected_counter.method,
                }
        card_presentation: dict[str, Any] | None = None
        character_roster: list[dict[str, Any]] | None = None
        action_hand: list[dict[str, Any]] | None = None
        action_hand_count: dict[str, Any] | None = None
        elemental_tuning: dict[str, Any] | None = None
        field_view = presence.score >= 0.65 and phase not in {
            "starting_hand",
            "reroll",
            "roll_result",
            "victory",
        }
        if field_view:
            card_presentation = detect_card_presentation(
                canonical,
                self.visual_matcher,
                tall_layout=tall_layout,
            )
            if card_presentation is None:
                elemental_tuning = detect_elemental_tuning(canonical, self.visual_matcher)
            visual_action = card_presentation is not None or elemental_tuning is not None
            if (
                at_ms >= self.next_roster_check_ms
                and not visual_action
                and (not tall_layout or self._tall_roster_ready)
            ):
                # Reference recordings retry quickly so the recorder's 10s
                # cadence receives the first stable post-animation frame.
                # Tall layouts use the cheaper cadence validated by their
                # delayed action-banner start.
                self.next_roster_check_ms = at_ms + (10_000 if tall_layout else 2000)
                character_roster = observe_character_roster(
                    canonical,
                    self.visual_matcher,
                    tall_layout=tall_layout,
                )
            if at_ms >= self.next_hand_check_ms and not visual_action and not tall_layout:
                # Sample action hand more frequently (1s) to reduce missed checks
                # when brief card animations or phase jitter skip the 2s cadence.
                self.next_hand_check_ms = at_ms + 1000
                action_hand_count = detect_action_hand_count(canonical)
                if action_hand_count is not None:
                    action_hand = observe_action_hand(
                        canonical,
                        self.visual_matcher,
                        hand_count=int(action_hand_count["count"]),
                    )
        banner = observe_action_banner(canonical) if field_view else None
        character_state: tuple[CharacterFact, ...] = ()
        action_controls: tuple[ActionControl, ...] = ()
        transition_band: TransitionBand | None = None
        transition_hint: TransitionHint | None = None
        opponent_row: OpponentRow | None = None
        extended = ExtendedFrame()
        if (
            field_view
            and not tall_layout
            and self.crop_zoom in {None, (1.0, 1.0)}
            and phase in {None, "action_phase", "end_phase", "localized_phase_banner"}
        ):
            phone = cv2.resize(canonical, (772, 360), interpolation=cv2.INTER_AREA)
            action_controls = observe_action_controls(phone)
            transition_band = observe_transition_band(phone)
            transition_hint = classify_transition(transition_band, phase, action_controls)
            blocked = (
                phase not in {None, "action_phase"}
                or card_presentation is not None or elemental_tuning is not None
                or transition_band is not None
                or any(control.kind in {"selection_confirm", "switch_confirm"}
                       for control in action_controls)
            )
            opponent_settled = self._opponent_field.push(
                at_ms, phone, action_controls,
                blocked=blocked or bool(banner and banner.get("verified")),
            )
            if not blocked:
                character_state, opponent_row = observe_character_frame(
                    phone, capacities=self.character_energy_capacities,
                    opponent_capacities=self.opponent_energy_capacities,
                    settled_opponent=opponent_settled,
                    variable_opponent_layout=self.variable_opponent_layout,
                )
            extended = observe_extended(
                phone, character_state,
                board_verified=bool(character_state or opponent_row) and not blocked
                and not bool(banner and banner.get("verified")),
                items=self.item_zones, profile=self.observation_profile,
                auras=self.aura_profiles, matcher=self.visual_matcher,
                cues=self.combat_cues,
            )
            character_state += extended.characters
        else:
            self._opponent_field.reset()
            if self.observation_profile and self.observation_profile.panels and not tall_layout:
                phone = cv2.resize(canonical, (772, 360), interpolation=cv2.INTER_AREA)
                extended = observe_extended(phone, (), board_verified=False,
                                            profile=self.observation_profile,
                                            matcher=self.visual_matcher)
                character_state = extended.characters
        # Do not apply fixed three-slot identity candidates to a row whose
        # visible positions have not been bound to persistent slots.
        if (opponent_row is not None or self.variable_opponent_layout) and character_roster is not None:
            character_roster = [
                item for item in character_roster if item.get("actor_side") != "opponent"
            ]
        spatial = None
        if self.spatial:
            from .spatial import frame_elements, source_crop
            spatial = frame_elements(
                canonical, phase=phase, details=details, field_dice=field_dice,
                presentation=card_presentation, roster=character_roster, hand=action_hand,
                tuning=elemental_tuning, banner=banner,
                hand_count=action_hand_count,
                character_state=character_state,
                action_controls=action_controls,
                transition_band=transition_band,
                transition_hint=transition_hint,
                opponent_row=opponent_row,
                phase_score=phase_score,
                crop=source_crop(frame, presence.viewport, content_bounds), zoom=self.crop_zoom,
                source_size=(frame.shape[1], frame.shape[0]),
            )
        return FrameAnalysis(
            at_ms=at_ms,
            presence=presence_as_dict(presence),
            phase=phase,
            phase_score=round(phase_score, 6),
            details=details,
            battle_counter=battle_counter,
            field_dice=field_dice,
            card_presentation=card_presentation,
            character_roster=character_roster,
            action_hand=action_hand,
            action_hand_count=action_hand_count,
            elemental_tuning=elemental_tuning,
            action_banner=banner,
            spatial=spatial,
            character_state=character_state,
            action_controls=action_controls,
            transition_band=transition_band,
            transition_hint=transition_hint,
            opponent_row=opponent_row,
            extended=extended,
        )
