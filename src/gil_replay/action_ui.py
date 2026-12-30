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
