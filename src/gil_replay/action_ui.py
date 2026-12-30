"""Passive visual UI hints for the calibrated 772x360 action field.

A bright or dim skill button is a rendered appearance, not a guarantee
that the game accepts input. No game input is used; the selection
control reuses existing context recognition. Skill and band observations
are independent of text.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from . import phone_screens
from . import phone_widgets as widgets

ControlState = Literal["active", "inactive", "unknown"]
TurnHint = Literal["player", "opponent"]
TransitionBand = Literal["gold", "blue", "muted"]
TransitionKind = Literal[
    "turn_announcement", "action_phase_banner", "end_phase_banner",
    "selection_banner", "unknown_banner",
]
_Y, _X = np.indices((41, 41)) - 20
_RADIUS = np.hypot(_X, _Y)
_RING = (_RADIUS >= 15) & (_RADIUS <= 19)
_INNER = _RADIUS <= 12
_ANGLE = np.arctan2(_Y, _X)
_SECTORS = tuple(_RING & np.greater_equal(_ANGLE, -np.pi + i*np.pi/4)
                 & np.less_equal(_ANGLE, -np.pi + (i+1)*np.pi/4) for i in range(8))


@dataclass(frozen=True)
class ActionControl:
    kind: Literal["skill_button", "turn_indicator", "selection_confirm", "switch_confirm", "end_round_prompt"]
    slot: int | None
    state: ControlState
    region: tuple[float, float, float, float]
    turn_hint: TurnHint | None = None


@dataclass(frozen=True)
class TransitionHint:
    """An observed announcement, never a completed phase or priority change."""

    kind: TransitionKind
    band: TransitionBand
    announced_side: TurnHint | None
    current_side: TurnHint | None
    phase_template: str | None

    def as_dict(self) -> dict[str, str | None]:
        return {
            "kind": self.kind, "band": self.band,
            "announced_side": self.announced_side, "current_side": self.current_side,
            "phase_template": self.phase_template, "scope": "visual_hint",
        }


def classify_transition(
    band: TransitionBand | None, phase: str | None,
    controls: tuple[ActionControl, ...],
) -> TransitionHint | None:
    """Interpret reviewed band variants without treating a color as a phase.

    Gold and blue turn announcements are calibrated on recorded 2-85
    and 2-130. The previous hourglass can still be visible. Muted bands
    are shared by action/selection announcements, so require positive
    context and abstain when context conflicts or is missing.
    """
    if band is None:
        return None
    sides = {c.turn_hint for c in controls
             if c.kind == "turn_indicator" and c.turn_hint is not None}
    current_side = next(iter(sides)) if len(sides) == 1 else None
    selection = any(c.kind == "selection_confirm" for c in controls)
    switching = any(c.kind == "switch_confirm" for c in controls)
    kind: TransitionKind = "unknown_banner"
    announced: TurnHint | None = None
    if not switching:
        if selection:
            if band == "muted" and phase not in {"action_phase", "end_phase"}:
                kind = "selection_banner"
        elif band == "gold":
            kind, announced = "turn_announcement", "player"
        elif band == "blue":
            kind, announced = "turn_announcement", "opponent"
        elif phase == "action_phase":
            kind = "action_phase_banner"
        elif phase == "end_phase":
            kind = "end_phase_banner"
    return TransitionHint(kind, band, announced, current_side, phase)


def _region(x: int, y: int, radius: int) -> tuple[float, float, float, float]:
    return ((x-radius)/772, (y-radius)/360, (x+radius+1)/772, (y+radius+1)/360)


def _matched_appearance(
    gray: np.ndarray, name: str, box: tuple[int, int, int, int], threshold: float,
) -> ControlState | None:
    """Match visible shape, then measure rendered brightness independently.

    Normalized correlation by itself cannot distinguish a darkened icon
    from a bright one. Unknown brightness is distinct from absent shape.
    The dim branch is an engineering candidate, not a calibrated claim of
    input availability. Legacy switch/end templates include Russian text.
    """
    left, top, right, bottom = box
    region = gray[top:bottom, left:right]
    ref = widgets.template(name)
    if (
        ref is None or region.shape[0] < ref.shape[0] or region.shape[1] < ref.shape[1]
        or float(ref.std()) < 1e-6
    ):
        return None
    scores = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < threshold:
        return None
    patch = region[y:y+ref.shape[0], x:x+ref.shape[1]].astype(np.float32)
    reference = ref.astype(np.float32)
    scale = float(patch.mean()) / max(1.0, float(reference.mean()))
    error = float(np.abs(patch - scale * reference).mean())
    if error > 15:
        return "unknown"
    if .82 <= scale <= 1.18:
        return "active"
    if .35 <= scale <= .70:
        return "inactive"
    return "unknown"


def _prompt_region(box: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    left, top, right, bottom = box
    return (left/772, top/360, right/772, bottom/360)


def observe_turn_hint(frame: np.ndarray) -> TurnHint | None:
    """Read the gold/blue hourglass; do not derive priority or a phase event."""
    if not widgets.valid(frame):
        return None
    if widgets.turn_indicator(frame):
        return "player"
    glyph = frame[172:189, 57:70].astype(np.int16)
    r, g, b = glyph.transpose(2, 0, 1)
    blue = (b-r > 22) & (b-g > 8) & (b > 115)
    # A blue glyph must occupy both lobes of the hourglass, not just a
    # stray blue highlight. Measured on 2-85 and 7-after.
    if (
        .22 <= float(blue.mean()) <= .48
        and blue[:6].any() and blue[-6:].any()
        and float(frame[171:190, 54:73, 0].mean()) < 150
    ):
        return "opponent"
    return None


def _skill_state(frame: np.ndarray, x: int) -> ControlState | None:
    tile = frame[289:330, x-20:x+21].astype(np.int16)
    r, g, b = tile.transpose(2, 0, 1)
    gold = (r > 125) & (g > 75) & (r-b > 25)
    bright = (r > 205) & (g > 150) & (r-b > 25)
    dim = (r < 175) & (g < 150)
    ring_fraction = float(gold[_RING].mean())
    bright_fraction = float(bright[_INNER].mean())
    dim_fraction = float(dim[_INNER].mean())
    if ring_fraction >= .55 and bright_fraction >= .20:
        return "active"
    # A charged burst can have a blue outer glow that obscures much of
    # the gold rim (phone-enemy-kenki-19). Retain the actual bright icon
    # and two concentric luminance peaks as independent positive cues.
    muted = (r > 95) & (r-b > 10) & (g > 65) & (g > b)
    luminance = tile.mean(2)
    radial = [float(luminance[np.abs(_RADIUS-n) < .7].mean()) for n in (14, 16, 18)]
    muted_coverage = min(float(muted[sector].mean()) for sector in _SECTORS)
    inner_peak = radial[0] - radial[1]
    outer_peak = radial[2] - radial[1]
    if (
        ring_fraction >= .18 and bright_fraction >= .35
        and muted_coverage >= .40 and inner_peak >= 24 and outer_peak >= 24
    ):
        return "active"
    if bright_fraction <= .02 and dim_fraction >= .90:
        if ring_fraction >= .30:
            return "inactive"
        # Dim burst buttons retain a continuous muted rim rather than the
        # saturated gold of other dim skills. Calibrated on Russian frames.
        if muted_coverage >= .55 and inner_peak >= 12 and outer_peak >= 5:
            return "inactive"
    return None


def _clear_left_slot(frame: np.ndarray) -> bool:
    """Require visible teal board, not merely a failed button match.

    The leftmost sample is shared by the four-button row and empty board
    beside the three-button row. Black/neutral masks are not empty board.
    """
    tile = frame[289:330, 547:588].astype(np.int16)
    r, g, b = tile.transpose(2, 0, 1)
    teal = (g-r >= 10) & (b-r >= 5) & (g >= 75) & (g < 205) & (np.abs(g-b) <= 35)
    return bool(float(teal.mean()) >= .85)


def observe_transition_band(frame: np.ndarray) -> TransitionBand | None:
    """Recognize the central banner's appearance, not its localized meaning.

    Four separated side windows must agree against the strips above and
    below. The center text is deliberately not sampled.
    """
    if not widgets.valid(frame):
        return None
    deltas = []
    colors = []
    for left, right in ((150, 240), (240, 280), (490, 530), (530, 620)):
        color = frame[171:187, left:right].mean((0, 1))
        background = (frame[158:165, left:right].mean((0, 1))
                      + frame[195:199, left:right].mean((0, 1))) / 2
        colors.append(color)
        deltas.append(color - background)
    if all(float(d.mean()) >= 30 for d in deltas):
        if all(c[0] - c[2] >= 30 for c in colors):
            return "gold"
        if all(c[2] - c[0] >= 35 for c in colors):
            return "blue"
    if all(d[1] <= -15 and d[2] <= -25 for d in deltas):
        return "muted"
    return None


def observe_action_controls(frame: np.ndarray) -> tuple[ActionControl, ...]:
    """Observe controls in positively bound three- or four-button layouts.

    The caller establishes field geometry. Missing and ambiguous controls
    stay unknown; the selection icon additionally requires existing context.
    """
    if not widgets.valid(frame) or widgets.card_panel(frame) or widgets.character_detail_panel(frame):
        return ()
    forced = widgets.forced_selection(frame)
    gray = widgets.gray(frame)
    confirm = _matched_appearance(gray, "confirm", (686, 294, 720, 330), .90)
    selection = forced is not None or (
        confirm is not None and phone_screens.selection(frame) is not None
    )
    if selection:
        if confirm is None:
            return ()
        return (ActionControl("selection_confirm", None, confirm, _region(702, 309, 20)),)

    turn = observe_turn_hint(frame)
    if turn is None:
        return ()
    observations = [
        ActionControl("turn_indicator", None, "active", _region(63, 180, 24), turn),
    ]
    if turn == "player":
        # The legacy switch label is corroborated by exactly one selected
        # portrait. The label alone cannot establish the icon's appearance.
        switch = _matched_appearance(gray, "switch", (598, 255, 740, 291), .88)
        if switch is not None:
            selected = [
                slot for slot, x in enumerate((307, 386, 465))
                if (result := widgets.switch_confirmation(frame, x)) and result["verified"]
            ]
            if len(selected) == 1:
                observations.append(ActionControl(
                    "switch_confirm", selected[0], confirm or "unknown", _region(702, 309, 20),
                ))
            else:
                # Positive prompt shape, but no stable target binding.
                # Preserve uncertainty and block character updates.
                observations.append(ActionControl(
                    "switch_confirm", None, "unknown", _prompt_region((598, 255, 740, 291)),
                ))
            # A switch prompt replaces the skill row. Ambiguous selection
            # must not turn the confirm icon into an extra skill.
            return tuple(observations)
    end = _matched_appearance(gray, "end", (94, 161, 234, 200), .83)
    if end is not None and widgets.end_prompt(frame):
        observations.append(ActionControl(
            "end_round_prompt", None, end, _prompt_region((94, 161, 234, 200)), turn,
        ))
    states = tuple(_skill_state(frame, x) for x in (567, 612, 657, 702))
    left, first, second, last = states
    # The shared middle pair binds the row. A positively visible left
    # control or positively visible empty board resolves its layout.
    # A covered rightmost button stays unknown without renumbering the
    # other controls. A covered leftmost control leaves the row unbound.
    centers: tuple[int, ...]
    row: tuple[ControlState | None, ...]
    if first is None or second is None:
        return tuple(observations)
    if left is not None:
        centers = (567, 612, 657, 702)
        row = states
    elif _clear_left_slot(frame):
        centers = (612, 657, 702)
        row = (first, second, last)
    else:
        return tuple(observations)
    observations.extend(
        ActionControl("skill_button", i, state, _region(x, 309, 20))
        for i, (x, state) in enumerate(zip(centers, row, strict=True))
        if state is not None
    )
    return tuple(observations)


class OpponentFieldStability:
    """Require reviewed blue/dim UI and adjacent low-motion field samples.

    This is an additional gate, not evidence of a turn, an action or a
    complete field. A rejected sample resets the candidate.
    """

    def __init__(self, max_gap_ms: int = 1500):
        self.max_gap_ms = max_gap_ms
        self.previous_at_ms: int | None = None
        self.previous: np.ndarray | None = None

    def reset(self) -> None:
        self.previous_at_ms = None
        self.previous = None

    def push(
        self, at_ms: int, frame: np.ndarray, controls: tuple[ActionControl, ...],
        *, blocked: bool = False,
    ) -> bool:
        turns = [c.turn_hint for c in controls if c.kind == "turn_indicator"]
        buttons = [(c.slot, c.state) for c in controls if c.kind == "skill_button"]
        if (
            blocked or not widgets.valid(frame) or turns != ["opponent"]
            or not {(0, "inactive"), (1, "inactive")}.issubset(buttons)
            or any(state != "inactive" for _, state in buttons)
            or len({slot for slot, _ in buttons}) != len(buttons)
        ):
            self.reset()
            return False
        if self.previous_at_ms is not None and at_ms <= self.previous_at_ms:
            self.reset()
            return False
        # Keep both complete character rows and the central transition-banner
        # region. The comparison is local and does not include the timer.
        field = frame[20:321, 250:510].astype(np.int16)
        stable = False
        if (
            self.previous is not None and self.previous_at_ms is not None
            and at_ms - self.previous_at_ms <= self.max_gap_ms
        ):
            difference = np.abs(field - self.previous)
            stable = all(
                float(region.mean()) <= 3.0
                and float((region > 24).mean()) <= .025
                for region in np.array_split(difference, 3, axis=0)
            )
        self.previous = field
        self.previous_at_ms = at_ms
        return stable
