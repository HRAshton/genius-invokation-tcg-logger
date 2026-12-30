"""Shared calibration settings for stream and offline recognition runs."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .aura_profile import load_aura_profile
from .aura_strip import AuraStripCalibration
from .character_item_profile import load_item_profile
from .character_item_vision import ItemZone
from .character_tracking import Side
from .combat_cue_profile import load_combat_cue_profile
from .combat_cues import CombatCueSpec
from .observation_profile import ObservationProfile, load_observation_profile


@dataclass(frozen=True)
class CalibrationProfiles:
    item_zones: tuple[ItemZone, ...] = ()
    observation_profile: ObservationProfile | None = None
    aura_profiles: dict[tuple[Side, int, bool], AuraStripCalibration] | None = None
    combat_cues: tuple[CombatCueSpec, ...] = ()

    def stream_kwargs(self) -> dict[str, Any]:
        return {"item_zones": self.item_zones, "observation_profile": self.observation_profile,
                "aura_profiles": self.aura_profiles, "combat_cues": self.combat_cues}

    def fingerprint(self) -> str:
        """Hash loaded geometry and image content, independent of file paths."""
        def encode(value: Any) -> Any:
            if isinstance(value, np.ndarray):
                return {"shape": value.shape, "dtype": str(value.dtype),
                        "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
            if is_dataclass(value) and not isinstance(value, type):
                return {"type": type(value).__name__,
                        "fields": {f.name: encode(getattr(value, f.name)) for f in fields(value)}}
            if isinstance(value, dict):
                pairs = [(encode(k), encode(v)) for k, v in value.items()]
                return {"entries": sorted(pairs, key=lambda pair: json.dumps(pair[0], sort_keys=True))}
            if isinstance(value, tuple | list | frozenset):
                sequence = sorted(value) if isinstance(value, frozenset) else value
                return [encode(item) for item in sequence]
            return value

        raw = json.dumps(encode(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_calibration_profiles(
    *, item: Path | None = None, observation: Path | None = None,
    aura: Path | None = None, combat: Path | None = None,
) -> CalibrationProfiles | None:
    if not any((item, observation, aura, combat)):
        return None
    return CalibrationProfiles(
        load_item_profile(item) if item else (),
        load_observation_profile(observation) if observation else None,
        load_aura_profile(aura) if aura else None,
        load_combat_cue_profile(combat) if combat else (),
    )
