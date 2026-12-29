"""Read the calibrated four-NPC preview without sending input."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .live_screens import preview_four_slots


@lru_cache(maxsize=1)
def _kenki_preview_anchors():
    boxes=((300,39,172,23),(345,72,92,20),(279,110,53,102),
           (359,110,54,102),(439,110,54,102),(569,38,25,25))
    path=Path(__file__).parent/'assets'/'widgets'/'kenki-preview.npz'
    with np.load(path,allow_pickle=False) as data:
        return [(box,data[str(i)]) for i,box in enumerate(boxes)]


def scout_kenki_preview(frame):
    """Read the exact recorded Kenki challenge lineup, with all art verified."""
    from .phone_widgets import correlation, valid
    if not valid(frame):
        return None
    for (x,y,w,h),ref in _kenki_preview_anchors():
        tile=frame[y:y+h,x:x+w]
        if correlation(tile,ref)<.93 or np.abs(tile.astype(np.int16)-ref.astype(np.int16)).mean()>15:
            return None
    return ['kenki_escort','maguu_kenki_boss','kenki_escort']


def selection_roster(frame, character_faces):
    """Read a three-character opening selection after verifying its controls."""
    from .phone_screens import regions
    from .phone_widgets import correlation, gray, valid
    if not valid(frame) or not character_faces:
        return None
    refs=regions().get('selection-new20',[])
    if not refs:
        return None
    (x,y,w,h),reference=refs[0]
    if correlation(gray(frame[y:y+h,x:x+w]),reference)<.93:
        return None
    matches=[_rank(frame,x,214,character_faces) for x in (277,355,434)]
    if any(m is None for m in matches):
        return None
    ids=[int(m['key']) for m in matches]
    return ids if len(set(ids))==3 else None


def action_roster(frame, character_faces):
    """Identify own cards, leaving positively defeated slots unnamed."""
    from .live_table import observe_active_slot
    from .phone_widgets import defeated
    slot=observe_active_slot(frame,(307,386,465))['slot']
    if slot is None or not character_faces:
        return None
    matches=[_rank(frame,x,197 if i==slot else 214,character_faces)
             for i,x in enumerate((277,355,434))]
    ids: list[int | None] = []
    for i,(match,x) in enumerate(zip(matches,(307,386,465), strict=False)):
        if defeated(frame,x) is True and i!=slot:
            ids.append(None)
        elif match is not None:
            ids.append(int(match['key']))
        else:
            return None
    known=[cid for cid in ids if cid is not None]
    return ids if ids[slot] is not None and len(known)==len(set(known)) else None


@lru_cache(maxsize=1)
def _selection_detail_anchors():
    boxes=((163,46,131,39),(163,90,143,191),(607,258,131,31))
    path=Path(__file__).parent/'assets'/'widgets'/'selection-detail.npz'
    with np.load(path,allow_pickle=False) as data:
        return [(box,data[str(i)]) for i,box in enumerate(boxes)]


def selection_detail(frame):
    from .phone_widgets import correlation, valid
    if not valid(frame):
        return False
    return all(correlation(frame[y:y+h,x:x+w],ref)>.93 and
               np.abs(frame[y:y+h,x:x+w].astype(np.int16)-ref.astype(np.int16)).mean()<15
               for (x,y,w,h),ref in _selection_detail_anchors())


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Missing reference image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@lru_cache(maxsize=1)
def _make_active_anchors():
    root=Path(__file__).parent/'assets'/'widgets'
    return [(box,_read_rgb(root / name))
            for box,name in (((604,283,138,43),'selection-make-active.png'),
                             ((155,40,6,209),'selection-panel-edge.png'))]


def selection_make_active(frame):
    """Recognize the active-selection panel with its confirmation button."""
    from .phone_widgets import valid
    if not valid(frame) or selected_slot(frame) is None:
        return False
    return all(np.abs(frame[y:y+h,x:x+w].astype(np.int16)-ref).mean()<8
               for (x,y,w,h),ref in _make_active_anchors())


def selection_activate_button(frame):
    """Recognize the confirmation button after the detail panel closes."""
    from .phone_widgets import valid
    if not valid(frame) or selected_slot(frame) is None:
        return False
    (x,y,w,h),ref=_make_active_anchors()[0]
    return np.abs(frame[y:y+h,x:x+w].astype(np.int16)-ref).mean()<8


def selection_button_visible(frame):
    """Identify the selection control before a card has been marked."""
    from .phone_widgets import correlation, gray, valid
    if not valid(frame):
        return False
    (x,y,w,h),ref=_make_active_anchors()[0]
    crop=frame[y:y+h,x:x+w]
    return (correlation(gray(crop),gray(ref))>.97 and
            np.abs(crop.astype(np.int16)-ref.astype(np.int16)).mean()<12)


def selected_slot(frame):
    from .phone_widgets import valid
    if not valid(frame):
        return None
    hits=[]
    for i,x in enumerate((307,386,465)):
        tile=frame[247:280,x-14:x+14].astype(np.int16)  # RGB
        if ((tile[:,:,0]>185)&(tile[:,:,1]>125)&(tile[:,:,2]<145)).mean()>.25:
            hits.append(i)
    return hits[0] if len(hits)==1 else None


@lru_cache(maxsize=1)
def npc_references():
    root = Path(__file__).parent / "assets" / "phone" / "fixtures"
    names = {"hydro_slime": "Hydro Slime",
             "cryo_hilichurl_shooter": "Cryo Hilichurl Shooter",
             "thunderaxe_mitachurl": "Thunderaxe Mitachurl",
             "electro_abyss_mage": "Electro Abyss Mage",
             "winged_dendroshroom": "Winged Dendroshroom"}
    return {key: (name, _read_rgb(root / f"preview-{key}.png")) for key, name in names.items()}


def _rank(frame, x, y, references, max_distance=40, min_margin=10):
    sample = frame[y+18:y+94, x+5:x+55].astype(np.float32)
    if sample.shape != (76, 50, 3):
        return None
    scores = []
    for key, image in references.items():
        if image is None:
            continue
        resized = cv2.resize(image, (60, 106), interpolation=cv2.INTER_AREA)
        distance = float(np.abs(sample - resized[18:94, 5:55]).mean())
        scores.append((distance, key))
    scores.sort(key=lambda item: item[0])
    if len(scores) < 2 or scores[0][0] > max_distance or scores[1][0]-scores[0][0] < min_margin:
        return None
    return {"key": scores[0][1], "distance": round(scores[0][0], 1),
            "margin": round(scores[1][0]-scores[0][0], 1)}


def scout_npcs(frame, reference):
    """Read the separate pre-duel opponent panel, preserving slot order."""
    from .phone_screens import four_preview
    if not four_preview(frame, reference):
        return None
    refs = {key: value[1] for key, value in npc_references().items()}
    slots = []
    for x in (230, 311, 392, 473):
        crop = cv2.resize(frame[103:221, x:x+70], (60, 106))
        match = _rank(crop, 0, 0, refs, max_distance=30, min_margin=20)
        slots.append(match["key"] if match else None)
    return slots


def read_four_preview(frame, reference, character_faces):
    """Return observed roster identities, keeping unmatched slots unknown."""
    if not preview_four_slots(frame, reference):
        return {"verified": False, "reason": "four_layout_unverified"}
    npcs = npc_references()
    foe = []
    for x in (238, 316, 394, 472):
        match = _rank(frame, x, 39, {key: value[1] for key, value in npcs.items()})
        foe.append({"npc_key": match["key"] if match else None,
                    "name": npcs[match["key"]][0] if match else None, "evidence": match})
    ours = []
    for x in (277, 355, 434):
        match = _rank(frame, x, 214, character_faces)
        ours.append({"id": int(match["key"]) if match else None, "evidence": match})
    return {"verified": all(r["npc_key"] for r in foe) and all(r["id"] for r in ours),
            "opponent": foe, "ours": ours, "layout": "four_npc"}


def enlarged_npc(frame):
    """Called only after the host verifies a four-slot detail panel."""
    if frame is None or frame.shape != (360, 772, 3):
        return None
    refs = npc_references()
    face = cv2.resize(frame[42:201, 52:147], (60, 106), interpolation=cv2.INTER_AREA)
    match = _rank(face, 0, 0, {k: v[1] for k, v in refs.items()}, 25, 15)
    if match:
        key = match["key"]
        return dict(npc_key=key, name=refs[key][0], evidence=match)

def _three_bottom_rims(frame):
    """Alternative geometry evidence for three gold-rimmed cards."""
    if frame.shape != (360, 772, 3):
        return False
    rows = []
    for x in (277, 355, 434):
        # Exclude corner decorations and HP/talent badges. RGB, signed math.
        tile = frame[144:149, x+7:x+53].astype(np.int16)
        gold = ((tile[:, :, 0] - tile[:, :, 2] > 20) &
                (tile[:, :, 0] > tile[:, :, 1])).mean(axis=1)
        if gold[-2:].max() > .20:
            return False
        rows.append(gold[:3] >= .80)
    return bool(np.logical_and.reduce(rows).any())


def _single_bottom_rim(frame):
    """Require one centered card rim and empty neighboring card positions."""
    def rim(x):
        tile=frame[144:149,x+7:x+53].astype(np.int16)
        gold=((tile[:,:,0]-tile[:,:,2]>20)&(tile[:,:,0]>tile[:,:,1])).mean(axis=1)
        return gold[:3].max()>=.80 and gold[-2:].max()<=.20
    return rim(355) and not rim(277) and not rim(434)


def _two_bottom_rims(frame):
    """Two centered card rims, with the three-card outer slots empty."""
    def rim(x):
        tile=frame[144:149,x+7:x+53].astype(np.int16)
        gold=((tile[:,:,0]-tile[:,:,2]>20)&(tile[:,:,0]>tile[:,:,1])).mean(axis=1)
        return gold[:3].max()>=.80 and gold[-2:].max()<=.20
    return all(rim(x) for x in (316,397)) and not any(rim(x) for x in (277,434))


def read_three_preview(frame, reference, character_faces, *, allow_single=False, allow_two=True):
    """Read both rows of a regular preview without opening individual panels."""
    from .live_screens import preview_visible, repeated_portrait_slots
    if not preview_visible(frame,reference) or preview_four_slots(frame,reference):
        return dict(verified=False)
    xs=(277,355,434)
    # Require the three visible enemy card borders before accepting a partial
    # layout. Their art may depict NPCs absent from the character catalog.
    own=[_rank(frame,x,214,character_faces) for x in xs]
    if any(m is None for m in own) or len({m['key'] for m in own})!=3:
        return dict(verified=False)
    ours=[dict(id=int(m['key']),evidence=m) for m in own]
    if allow_single and _single_bottom_rim(frame) and not _three_bottom_rims(frame):
        return dict(verified=False,own_verified=True,opponent_verified=False,
                    layout='own_only',ours=ours,
                    opponent=[dict(id=None,reason='unverified_npc_or_character')])
    if allow_two and _two_bottom_rims(frame) and not _three_bottom_rims(frame):
        return dict(verified=False,own_verified=True,opponent_verified=False,
                    layout='own_only',ours=ours,
                    opponent=[dict(id=None,reason='unverified_npc_or_character') for _ in range(2)])
    foe=[_rank(frame,x,39,character_faces) for x in xs]
    repeated = repeated_portrait_slots([frame[57:133, x+5:x+55] for x in xs])
    if repeated or any(m is None for m in foe) or len({m['key'] for m in foe})!=3:
        band=frame[65:130].min(2).mean(0)
        edge=band-(np.roll(band,4)+np.roll(band,-4))/2
        edges = [float(edge[x-2:x+3].max())>12 for x in (277,337,355,416,433,495)]
        vertical = all(edges)
        # Light artwork and animated starting talents can wash out a vertical
        # border. The bottom gold rims give independent three-slot geometry:
        # require all three long, horizontal rims at the same height, with a
        # clear transition to the teal table below. This is not identity evidence.
        if not vertical and not (all(any(edges[i:i+2]) for i in (0,2,4))
                                 and _three_bottom_rims(frame)):
            return dict(verified=False)
        return dict(verified=False,own_verified=True,opponent_verified=False,
                    layout='three_partial',ours=ours,
                    opponent=[dict(id=None,reason='unverified_npc_or_character') for _ in xs])
    return dict(verified=True,own_verified=True,opponent_verified=True,
                layout='three_characters',ours=ours,
                opponent=[dict(id=int(m['key']),evidence=m) for m in foe])
