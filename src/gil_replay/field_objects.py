"""Evidence for explicitly calibrated field zones and inspected objects.

Geometry, empty references and identity references are supplied by the host.
No layout or object identity is assumed for an uncalibrated zone.
"""
from dataclasses import dataclass
from typing import Any

import numpy as np

from .phone_widgets import correlation, valid


@dataclass(frozen=True)
class Zone:
    side: str
    kind: str
    box: tuple[int,int,int,int]
    empty: np.ndarray | None = None
    occupied: np.ndarray | None = None

def _matches(tile,ref):
    if ref is None or tile.shape!=ref.shape or ref.size==0:
        return False
    return (correlation(tile,ref)>.95 and
            np.abs(tile.astype(np.int16)-ref.astype(np.int16)).mean()<=15)

def observe_zones(frame,zones):
    rows=[]
    for zone in zones:
        x,y,w,h=zone.box
        state="unknown"
        reason="uncalibrated"
        if valid(frame) and x>=0 and y>=0 and w>0 and h>0 and x+w<=772 and y+h<=360:
            tile=frame[y:y+h,x:x+w]
            empty=_matches(tile,zone.empty)
            occupied=_matches(tile,zone.occupied)
            if empty!=occupied:
                state="empty" if empty else "occupied"
                reason="reference_match"
            elif empty:
                reason="ambiguous_references"
            else:
                reason="reference_unmatched"
        rows.append(dict(side=zone.side,kind=zone.kind,box=list(zone.box),state=state,reason=reason))
    return rows

def inspect_object(frame, *, panel_verified, box, catalog, faces, allowed=None,
                   usage=None, usage_templates=None):
    """Read an inspected card only after its panel has been verified.

    Usage templates map integer counts to RGB crops at the supplied usage box.
    """
    from .card_vision import match_face
    result: dict[str, Any] = dict(id=None,uses=None,unknown={})
    if not valid(frame) or not panel_verified:
        result["unknown"]["panel"]="unverified"
        return result
    match=match_face(frame,box,catalog,faces,allowed=allowed)
    if match:
        result.update(match)
    else:
        result["unknown"]["id"]="ambiguous_art"
    if usage is not None and usage_templates:
        x,y,w,h=usage
        tile=frame[y:y+h,x:x+w]
        counts=[n for n,ref in usage_templates.items() if _matches(tile,ref)]
        if len(counts)==1:
            result["uses"]=counts[0]
    if result["uses"] is None:
        result["unknown"]["uses"]="unverified"
    return result

def stable_observations(first,second,keys):
    """Retain only fields with equal, non-null observations across two frames."""
    return {key: first[key] if key in first and first.get(key) is not None
            and first.get(key)==second.get(key) else None for key in keys}


def agreed(values, minimum=2):
    """Missing votes are harmless. Conflicting observations always veto."""
    known = [v for v in values if v is not None]
    if len(known) >= minimum and len(set(known)) == 1:
        return known[0]
    return None
