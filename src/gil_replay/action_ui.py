"""Passive visual UI hints for the calibrated 772x360 action field.

A bright or dim skill button is a rendered appearance, not a guarantee
that the game accepts input. No text or game input is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from . import phone_widgets as widgets

ControlState = Literal["active", "inactive"]
TurnHint = Literal["player", "opponent"]
_Y, _X = np.indices((41, 41)) - 20
_RADIUS = np.hypot(_X, _Y)
_RING = (_RADIUS >= 15) & (_RADIUS <= 19)
_INNER = _RADIUS <= 12


@dataclass(frozen=True)
class ActionControl:
    kind: Literal["skill_button", "turn_indicator"]
    slot: int | None
    state: ControlState
    region: tuple[float, float, float, float]
    turn_hint: TurnHint | None = None


def _region(x: int, y: int, radius: int) -> tuple[float, float, float, float]:
    return ((x-radius)/772, (y-radius)/360, (x+radius+1)/772, (y+radius+1)/360)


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
    if ring_fraction >= .30 and bright_fraction <= .02 and dim_fraction >= .90:
        return "inactive"
    return None


def observe_action_controls(frame: np.ndarray) -> tuple[ActionControl, ...]:
    """Observe two jointly visible buttons on the reviewed three-button row.

    The caller establishes field geometry. Unreviewed positions, dim third
    buttons, occluded rows and missing indicators are left unknown.
    """
    turn = observe_turn_hint(frame)
    if turn is None or widgets.card_panel(frame) or widgets.character_detail_panel(frame):
        return ()
    if widgets.forced_selection(frame) is not None:
        return ()
    observations = [
        ActionControl("turn_indicator", None, "active", _region(63, 180, 24), turn),
    ]
    first, second = (_skill_state(frame, x) for x in (612, 657))
    # Two aligned circular rims and icon colors must both agree with the
    # recorded row layout. An isolated gold card edge is not a button.
    if first is not None and second is not None:
        observations.extend((
            ActionControl("skill_button", 0, first, _region(612, 309, 20)),
            ActionControl("skill_button", 1, second, _region(657, 309, 20)),
        ))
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
            or sorted(buttons, key=lambda item: str(item[0])) != [(0, "inactive"), (1, "inactive")]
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
