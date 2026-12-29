"""Read-only observations of encounter and deck screens in calibrated phone layouts.

References describe one recorded UI revision. Identity and metadata require an
explicit catalog. Coordinates are observations and never instructions to tap.
"""
import json
from functools import lru_cache

import numpy as np

from . import card_vision, deck_vision
from .phone_widgets import ASSETS, correlation, valid


@lru_cache(maxsize=1)
def _prince_anchors():
    boxes=((510,166,84,28),(29,7,37,30),(126,5,92,30))
    with np.load(ASSETS/"world-prince.npz",allow_pickle=False) as data:
        return [(box,data[str(i)]) for i,box in enumerate(boxes)]


def world_prince(frame):
    """Recognize the recorded Prince interaction prompt in the open world."""
    if not valid(frame):
        return False
    for (x,y,w,h),ref in _prince_anchors():
        tile=frame[y:y+h,x:x+w]
        if correlation(tile,ref)<.93 or np.abs(tile.astype(np.int16)-ref.astype(np.int16)).mean()>15:
            return False
    return True


@lru_cache(maxsize=1)
def _prince_dialogue_anchors():
    boxes=((80,10,49,20),(330,258,91,19))
    with np.load(ASSETS/"prince-dialogue.npz",allow_pickle=False) as data:
        return [(box,data[str(i)]) for i,box in enumerate(boxes)]


def prince_dialogue(frame):
    """Recognize Prince's dialogue with the automatic mode button off."""
    if not valid(frame):
        return False
    return all(correlation(frame[y:y+h,x:x+w],ref)>.93 and
               np.abs(frame[y:y+h,x:x+w].astype(np.int16)-ref.astype(np.int16)).mean()<15
               for (x,y,w,h),ref in _prince_dialogue_anchors())


@lru_cache(maxsize=1)
def _prince_options_anchors():
    boxes=((80,10,49,20),(330,258,91,19),(472,131,208,27),(472,224,208,29))
    with np.load(ASSETS/"prince-options.npz",allow_pickle=False) as data:
        return [(box,data[str(i)]) for i,box in enumerate(boxes)]


def prince_options(frame):
    """Recognize the recorded Prince menu and its tavern challenge option."""
    if not valid(frame):
        return False
    return all(correlation(frame[y:y+h,x:x+w],ref)>.93 and
               np.abs(frame[y:y+h,x:x+w].astype(np.int16)-ref.astype(np.int16)).mean()<15
               for (x,y,w,h),ref in _prince_options_anchors())


@lru_cache(maxsize=1)
def _tavern_kenki_anchors():
    boxes=((487,22,173,23),(486,269,190,21),(465,311,220,27))
    with np.load(ASSETS/"tavern-kenki.npz",allow_pickle=False) as data:
        return [(box,data[str(i)]) for i,box in enumerate(boxes)]


def tavern_kenki(frame):
    """Recognize the recorded Maguu Kenki tavern challenge card."""
    if not valid(frame):
        return False
    return all(correlation(frame[y:y+h,x:x+w],ref)>.93 and
               np.abs(frame[y:y+h,x:x+w].astype(np.int16)-ref.astype(np.int16)).mean()<15
               for (x,y,w,h),ref in _tavern_kenki_anchors())

@lru_cache(maxsize=1)
def _surrender_anchors():
    spec=json.loads((ASSETS/"surrender-ui.json").read_text(encoding="utf-8-sig"))["boxes"]
    with np.load(ASSETS/"surrender-ui.npz",allow_pickle=False) as data:
        return {name:[(box,data[f"{name}_{i}"]) for i,box in enumerate(boxes)]
                for name,boxes in spec.items()}

def surrender_screen(frame):
    """Recognize the calibrated Russian surrender menu or confirmation dialog.

    All anchors must agree. An unknown or ambiguous frame never authorizes input.
    """
    if not valid(frame):
        return None
    hits=[]
    for name,refs in _surrender_anchors().items():
        for (x,y,w,h),ref in refs:
            _tile=frame[y:y+h,x:x+w]
            if correlation(tile,ref)<.93 or np.abs(tile.astype(np.int16)-ref.astype(np.int16)).mean()>15:
                break
        else:
            hits.append(name)
    return hits[0] if len(hits)==1 else None

@lru_cache(maxsize=1)
def anchors():
    spec=json.loads((ASSETS/"encounter-ui.json").read_text(encoding="utf-8-sig"))
    with np.load(ASSETS/"encounter-ui.npz", allow_pickle=False) as data:
        return {name:[(box,data[f"{name}_{i}"]) for i,box in enumerate(row["boxes"])]
                for name,row in spec.items()}

def classify(frame):
    if not valid(frame):
        return dict(screen=None,unknown="layout_unknown")
    surrender=surrender_screen(frame)
    if surrender:
        return dict(screen=surrender)
    if world_prince(frame):
        return dict(screen="world_prince")
    if prince_options(frame):
        return dict(screen="prince_options")
    if tavern_kenki(frame):
        return dict(screen="tavern_kenki")
    if prince_dialogue(frame):
        return dict(screen="prince_dialogue")
    hits=[]
    for name, refs in anchors().items():
        if name=="deck_slots":
            continue
        scores=[]
        for (x,y,w,h),ref in refs:
            tile=frame[y:y+h,x:x+w]
            score=correlation(tile,ref)
            error=float(np.abs(tile.astype(np.int16)-ref.astype(np.int16)).mean())
            # Dialogue option icons are small and lose color detail after
            # resampling. All anchors must still pass together.
            threshold,limit=(.93,20) if name=="dialogue_options" else (.93,15)
            if score<threshold or error>limit:
                break
            scores.append(score)
        if len(scores)==len(refs):
            hits.append((name,min(scores)))
    # Options include the dialogue background. Prefer the more specific screen.
    if any(n=="dialogue_options" for n,_ in hits):
        hits=[h for h in hits if h[0]!="dialogue"]
    from . import phone_screens
    if not hits and phone_screens.prebattle_controls(frame):
        return dict(screen="prebattle", source="duel_controls")
    if not hits and phone_screens.opponent_preview_header(frame):
        return dict(screen="opponent_preview", source="opponent_preview_controls")
    if not hits:
        for ref, name in (("deck-invalid20","invalid_deck"),("slot-list","deck_selector"),
                          ("prebattle-scout20","prebattle")):
            if phone_screens.reference_visible(frame,ref):
                hits.append((name,.93))
    if len(hits)!=1:
        return dict(screen=None,unknown="ambiguous" if hits else "unmatched")
    return dict(screen=hits[0][0],score=round(hits[0][1],3))

# Regions are observed controls in the recorded layout. Text is not inferred.
CONTROLS={
    "world_prince":[("interact",(504,165,95,30))],
    "prince_dialogue":[("auto",(80,10,49,20))],
    "prince_options":[("tavern_challenge",(472,131,208,27))],
    "tavern_kenki":[("challenge_details",(465,311,220,27))],
    "surrender_menu":[("surrender",(528,96,160,21))],
    "surrender_confirm":[("cancel",(225,257,153,27)),("confirm",(394,257,154,27))],
    "dialogue_options":[("option",(468,161,232,31)),("option",(468,193,232,32)),
                        ("option",(468,226,232,29))],
    "deck_selector":[("edit",(246,315,137,37)),("select",(405,316,139,38))],
    "deck_slots":[("select",(405,316,139,38))],
    "deck_cards":[("save",(590,315,139,37))],
    "deck_team":[("save",(590,315,139,37))],
    "friendly":[("invite",(530,302,110,31))],
    "opponent_team":[("close",(567,20,25,22))],
    "opponent_preview":[("close",(570,38,24,25))],
    "prebattle":[("start",(578,310,110,30))],
}

def card_details(cid,catalog):
    row=catalog.get(cid) if catalog else None
    if row is None:
        return None
    # Preserve source fields including type, cost and description.
    return dict(row)

def observe(frame, *, sections=None, profile="planning", catalog=None, faces=None, icons=None, characters=None, character_faces=None):
    """Return a JSON-compatible projection. Unknown fields remain explicit."""
    profiles={"minimal":("screen",), "planning":("screen","controls","cards","characters"),
              "input":("screen","controls"),"diagnostics":("screen","controls","cards","characters","evidence"),
              "full":("screen","controls","cards","characters","evidence")}
    if profile not in profiles:
        raise ValueError("unknown profile")
    fields=set(profiles[profile] if sections is None else sections)
    if fields-set(profiles["full"]):
        raise ValueError("unknown section")
    result=dict(schema="gil.encounter.v1")
    screen=classify(frame)
    name=screen.get("screen")
    if "screen" in fields:
        result["screen"]=screen
    if "controls" in fields:
        result["controls"]=[dict(kind=k,box=list(b),index=i) for i,(k,b) in
                            enumerate(CONTROLS.get(name,[]))]
    if "controls" in fields and name=="prebattle" and screen.get("source")=="duel_controls":
        # The shared points lie within both verified button layouts.
        result["controls"] = [dict(kind=k,box=list(b),index=i) for i,(k,b) in
            enumerate((("start",(604,313,73,23)), ("opponent_team",(465,310,100,30)),
                       ("deck_selector",(465,272,220,28))))]
    if "controls" in fields and name=="dialogue_options":
        labels=["Play Genius Invokation TCG","Choose a deck first","Finish the errands first"]
        for i,control in enumerate(result["controls"]):
            # Labels belong to this exact recorded option image only.
            (x,y,w,h),ref=anchors()["dialogue_options"][i+1]
            tile=frame[y:y+h,x:x+w]
            if np.array_equal(frame[[174,205,237][i]-7:[174,205,237][i]+7,494:690],
                              _option_text()[i]):
                control["label"]=labels[i]
            else:
                control["label"]=None
    if "controls" in fields and name=="deck_selector":
        result["deck_slots"]=[dict(slot=i, observation=deck_vision.locate_slot(frame,i,None))
                              for i in range(1,5)]
    if "evidence" in fields:
        result["evidence"]=dict(source="calibrated_phone_772x360",
                                reference=name,unknown=screen.get("unknown"))
    if "cards" in fields:
        result["cards"]=[]
        if name=="deck_cards":
            if catalog is None or faces is None:
                result["cards_unknown"]="references_required"
            else:
                for row in deck_vision.read_page(frame,catalog,faces) if _editor_verified(frame) else _page(frame,catalog,faces):
                    cid=row["id"]
                    result["cards"].append(dict(box=[row["x"],55,44,76],id=cid,
                        count=row["count"],details=card_details(cid,catalog),
                        unknown=None if cid is not None else "ambiguous_art"))
        elif name=="deck_team":
            if characters is None or character_faces is None:
                result["cards_unknown"]="character_references_required"
            else:
                rows={i:dict(id=i,art=i) for i in characters}
                for x in range(94,710,78):
                    match=card_vision.match_face(frame,(x,175,69,118),rows,character_faces)
                    cid=match["id"] if match else None
                    result["cards"].append(dict(box=[x,175,69,118],id=cid,
                        details=characters.get(cid),unknown=None if cid is not None else "ambiguous_art"))
    if "characters" in fields:
        result["characters"]=[]
        if name=="deck_team":
            if icons is None:
                result["characters_unknown"]="references_required"
            else:
                try:
                    result["characters"]=deck_vision.character_icons(frame,icons)
                    if characters:
                        for row in result["characters"]:
                            row["details"]=characters.get(row["id"])
                except ValueError:
                    result["characters_unknown"]="ambiguous_art"
    return result

def _editor_verified(frame):
    from . import phone_screens
    return phone_screens.reference_visible(frame,"deck-cards20",.94)

def _page(frame,catalog,faces):
    # Screen has already been verified by the encounter classifier.
    rows=[]
    for x in range(98,671,51):
        match=card_vision.match_face(frame,(x,55,44,76),catalog,faces,min_margin=.018)
        rows.append(dict(x=x,id=match["id"] if match else None,
                         count=deck_vision.read_count(frame,x)))
    return rows

@lru_cache(maxsize=1)
def _option_text():
    with np.load(ASSETS/"encounter-ui.npz",allow_pickle=False) as data:
        return [data[f"option_text_{i}"] for i in range(3)]
