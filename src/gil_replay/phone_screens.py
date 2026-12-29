"""Phone screen and reference observations. Positive matches require calibrated regions."""
import json
from functools import lru_cache
from typing import Any

import numpy as np

from .phone_widgets import ASSETS, correlation, gray, same_region, valid


@lru_cache(maxsize=1)
def regions():
    spec=json.loads((ASSETS/"screen-regions.json").read_text(encoding="utf8"))
    with np.load(ASSETS/"screen-regions.npz") as archive:
        return {name:[(box,archive[f"{name}_{i}"]) for i,box in enumerate(boxes)
                      if f"{name}_{i}" in archive] for name,boxes in spec.items()}

def reference_visible(frame,name,threshold=.93):
    if not valid(frame):
        return False
    refs=regions().get(name,[])
    return bool(refs and all(correlation(gray(frame[y:y+h,x:x+w]),ref)>threshold
                             for (x,y,w,h),ref in refs))

def ganyu_talent_prompt(frame, reference):
    """Verify equip text, selected Ganyu, payment and play button together."""
    boxes = [(183,170,407,20),(287,235,40,39),(322,294,126,23),(644,77,77,82),(645,165,35,35)]
    return valid(frame) and valid(reference) and all(
        same_region(frame, reference, box) > (.75 if box[0] == 287 else .90) for box in boxes)


def forced_agent_panel(frame, reference):
    boxes = [(162,48,119,34),(322,75,124,23),(330,171,173,18),
             (450,253,29,29),(686,294,34,36)]
    return valid(frame) and valid(reference) and all(
        same_region(frame, reference, box) > (.75 if box[0] == 450 else .94) for box in boxes)


@lru_cache(maxsize=1)
def duel_controls():
    with np.load(ASSETS / "duel-controls.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _control_match(frame, key, box, dx=0, dy=0):
    """Match invariant UI controls with small layout shifts, not encounter text."""
    import cv2
    x, y, w, h = box
    ref = duel_controls()[key]
    region = frame[y-dy:y+h+dy, x-dx:x+w+dx]
    scores = cv2.matchTemplate(gray(region), gray(ref), cv2.TM_CCOEFF_NORMED)
    _, score, _, (sx, sy) = cv2.minMaxLoc(scores)
    tile = region[sy:sy+h, sx:sx+w]
    return score > .93 and np.abs(tile.astype(np.int16)-ref).mean() < 15


def prebattle_controls(frame):
    """Recognize the pre-duel panel without matching title, rules or deck name.

    Both button layouts keep the existing verified tap points inside controls.
    Require the deck label, opponent control and start control together.
    """
    return bool(valid(frame) and
        _control_match(frame, "deck_label", (465,256,120,14), 2, 2) and
        _control_match(frame, "opponent_button", (465,310,100,30), 2, 2) and
        (_control_match(frame, "start_regular", (578,310,110,30), 3, 2) or
         _control_match(frame, "start_challenge", (590,310,98,30), 3, 2)))


def opponent_preview_header(frame):
    """The opponent-preview modal header and close control are independent of art."""
    if not valid(frame):
        return False
    refs = regions().get("opponent-preview20", [])[:2]
    return len(refs) == 2 and all(
        correlation(gray(frame[y:y+h,x:x+w]), ref) > .93
        for (x,y,w,h),ref in refs)


def initial_roster_preview(frame):
    """Recognize the initial-team variant and the three actual card borders."""
    if not opponent_preview_header(frame) or not _control_match(
            frame, "initial_team", (325,70,128,21), 2, 2):
        return False
    # Bright horizontal card borders over the dark preview background.
    # Geometry is checked independently of artwork/identity, including duplicates.
    for x in (305,386,467):
        top = frame[103:106,x-25:x+25].astype(np.int16)
        bottom = frame[218:221,x-25:x+25].astype(np.int16)
        if (top.mean(2)>125).mean()<.6 or (bottom.mean(2)>125).mean()<.6:
            return False
    return True


def generic_opponent_slots(frame):
    """Read card positions from the preview chrome and borders, independent of art."""
    if not opponent_preview_header(frame):
        return None
    def rim(x):
        return min(float((frame[y:y+3,x-25:x+25].mean(2)>125).mean())
                   for y in (103,218))
    # The single and four-card panels use the same title but different spacing.
    if _control_match(frame, "initial_team", (325,70,128,21), 2, 2):
        four=(265,346,427,508)
        if all(rim(x)>=.60 for x in four):
            return four
        if rim(386)>=.80 and all(rim(x)<.45 for x in (305,467)):
            return (386,)
        two=(345,426)
        if all(rim(x)>=.60 for x in two) and all(rim(x)<.45 for x in (265,508,305,467)):
            return two
    three=(305,386,467)
    if all(rim(x)>=.60 for x in three) and all(rim(x)<.45 for x in (265,508)):
        return three
    return None


def preview_art_agrees(first, second, centers):
    """Confirm the same visible card art in two frames without assigning identities."""
    if not valid(first) or not valid(second) or not centers:
        return False
    for x in centers:
        a,b=(f[110:214,x-27:x+27] for f in (first,second))
        if a.std()<12 or b.std()<12 or np.abs(a.astype(np.int16)-b.astype(np.int16)).mean()>14:
            return False
    return True


def deck_phase(frame):
    if prebattle_controls(frame):
        return "prebattle"
    for name,phase in (("deck-invalid20","invalid_deck"),("deck-selector20","deck_selector"),
                       ("prebattle20","prebattle"),("prebattle-scout20","prebattle")):
        if reference_visible(frame,name):
            return phase
    return None

def selection(frame):
    if reference_visible(frame,"selection-new20",.90):
        return dict(phase="selection",living_slots=[0,1,2])
    if not valid(frame):
        return None
    refs=regions().get("selection-opening-field",[])
    if len(refs)!=4 or correlation(gray(frame)[260:288,610:732],refs[0][1])<=.93:
        return None
    portraits=[correlation(gray(frame)[y:y+h,x:x+w],ref) for (x,y,w,h),ref in refs[1:]]
    if sum(v>.60 for v in portraits)<2:
        return None
    ref=regions()["selection-forced-reference"][0][1]
    living=[]
    for i,(x,score) in enumerate(zip((307,386,465),portraits, strict=False)):
        if correlation(gray(frame)[240:291,x-20:x+21],ref)<=.70 and score>.60:
            living.append(i)
    return dict(phase="selection",living_slots=living)

def same_hand(a,b):
    if not valid(a) or not valid(b):
        return False
    return all(same_region(a,b,(x-24,145,48,66))>=.90 for x in (165,275,386,495,605))

def match_roster_art(frame,art,centers):
    """Verify supplied roster crops against the current field."""
    if not valid(frame) or len(art)!=len(centers) or not art:
        return False
    from .phone_widgets import defeated
    if any(not x-22 >= 0 or x+22>772 or ref.shape!=(70,40,3)
           for ref,x in zip(art,centers, strict=False)):
        return False
    matches=[correlation(frame[190:322,x-22:x+22],ref)>.68
             for ref,x in zip(art,centers, strict=False)]
    # A defeated portrait is replaced by a verified knockout emblem. At least
    # one surviving portrait must still bind the field to the saved roster.
    return any(matches) and all(ok or defeated(frame,x) is True
                                for ok,x in zip(matches,centers, strict=False))

def four_preview(frame, reference):
    """Require all four portrait interiors and the panel title."""
    if not valid(frame) or not valid(reference):
        return False
    boxes = [(300,39,172,23)] + [(x-31,108,62,108) for x in (265,346,427,508)]
    return all(same_region(frame, reference, box) > .94 for box in boxes)

def preview_portraits(frame,faces,centers=(305,386,467), *, allow_catalog_duplicates=False):
    if not valid(frame) or len(faces)<2:
        return [dict(id=None,reason="references_unknown") for _ in centers]
    from .live_screens import repeated_portrait_slots
    repeated = repeated_portrait_slots([frame[126:202, x-25:x+25] for x in centers])
    rows: list[dict[str, Any]] = []
    for index, x in enumerate(centers):
        if index in repeated and not allow_catalog_duplicates:
            rows.append(dict(id=None, reason="repeated_portrait_unverified"))
            continue
        sample=frame[108:216,x-31:x+31].astype(np.float32)
        scores=[]
        import cv2
        for cid,face in faces.items():
            ref=cv2.resize(face,(70,118))[5:113,4:66].astype(np.float32)
            if ref.shape==sample.shape:
                scores.append((float(np.abs(sample-ref).mean()),cid))
        scores.sort()
        if len(scores)<2 or scores[0][0]>28 or scores[1][0]-scores[0][0]<12:
            rows.append(dict(id=None,reason="ambiguous_art"))
        else:
            d,cid=scores[0]
            rows.append(dict(id=cid,distance=round(d,1),margin=round(scores[1][0]-d,1)))
    if allow_catalog_duplicates and repeated:
        # Repeated art is not itself proof of identity. Require *every* repeated
        # slot to independently match the same catalog entry with a strong margin.
        matches = [rows[i] for i in repeated]
        ids = {row.get("id") for row in matches}
        if (None in ids or len(ids)!=1 or any(row.get("distance",100)>24 or
                row.get("margin",0)<18 for row in matches)):
            for i in repeated:
                rows[i] = dict(id=None, reason="repeated_portrait_unverified")
    return rows

def calibrated_regions_match(frame,regions):
    """Check caller-calibrated UI anchors, including color error."""
    if not valid(frame) or not regions:
        return False
    for (x,y,w,h),ref in regions:
        part=frame[y:y+h,x:x+w]
        if part.shape!=ref.shape or ref.std()<8 or correlation(part,ref)<.95:
            return False
        if np.abs(part.astype(np.float32)-ref.astype(np.float32)).mean()>15:
            return False
    return True

def compare_frames(a,b):
    if not valid(a) or not valid(b):
        return False
    d=np.abs(a.astype(np.int16)-b.astype(np.int16)).max(2)>48
    return bool(d.mean()<.115 and all(d[y:y+h,x:x+w].mean()<.22 for x,y,w,h in
                                      ((555,296,160,25),(700,80,32,155),(275,195,210,95))))





def equipment_confirmation(frame, reference, target):
    """Check an equip dialog and the selected character against a known layout."""
    import cv2

    from .phone_widgets import same_region, valid
    if not valid(frame) or not valid(reference) or target not in (0,1,2):
        return False
    if any(same_region(frame,reference,box)<.92 for box in ((322,294,126,23),(708,8,24,25))):
        return False
    def gray(a): return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    # The localized equip label can shift horizontally with the character name.
    label=gray(reference[170:190,183:258])
    if cv2.matchTemplate(gray(frame[167:193,100:660]),label,cv2.TM_CCOEFF_NORMED).max()<.90:
        return False
    mark=gray(reference[240:266,294:320])
    scores=[float(cv2.matchTemplate(gray(frame[225:300,x-22:x+22]),mark,
                                   cv2.TM_CCOEFF_NORMED).max()) for x in (307,386,465)]
    return scores[target]>=.92 and scores[target]-max(v for i,v in enumerate(scores) if i!=target)>.12
