"""Deck editor recognition using externally supplied catalog artwork."""
import numpy as np

from . import card_vision
from . import phone_screens as screens
from .phone_widgets import ASSETS, correlation, gray, template, valid


def read_count(frame,x):
    if not valid(frame) or not 0<=x<=731:
        return None
    tile=gray(frame[119:130,x+33:x+41])
    scores=sorted(((correlation(tile,template(f"count-{n}")),n) for n in (1,2)),reverse=True)
    return scores[0][1] if scores[0][0]>.75 and scores[0][0]-scores[1][0]>.15 else None

def read_page(frame,catalog,faces,allow_uncertain=False):
    if not screens.reference_visible(frame,"deck-cards20",.94):
        raise ValueError("deck editor unverified")
    rows=[]
    for x in range(98,671,51):
        match=card_vision.match_face(frame,(x,55,44,76),catalog,faces,min_margin=.018)
        uncertain=False
        if match is None and allow_uncertain:
            match=card_vision.match_face(frame,(x,55,44,76),catalog,faces,min_margin=.007)
            uncertain=match is not None
        rows.append(dict(x=x,id=match["id"] if match else None,count=read_count(frame,x),
                         match=match,uncertain=uncertain))
    return rows

def character_icons(frame,icons):
    if not valid(frame) or len(icons)<2:
        raise ValueError("character portrait unverified")
    yy,xx=np.indices((64,64))
    mask=((xx-32)**2+(yy-32)**2<24**2)&~((xx<20)&(yy<20))
    team=[]
    for x in (303,401,499):
        sample=frame[56:120,x-32:x+32].astype(np.float32)
        scores=sorted((float(np.abs(sample[mask]-icon.astype(np.float32)[mask]).mean()),i)
                      for i,icon in icons.items() if icon.shape==(64,64,3))
        if len(scores)<2 or scores[0][0]>22 or scores[1][0]-scores[0][0]<15:
            raise ValueError("character portrait unverified")
        team.append(dict(id=scores[0][1],distance=round(scores[0][0],1)))
    return team

def locate_slot(frame,slot,regions):
    import cv2
    if not valid(frame) or slot not in (1,2,3,4):
        return None
    x,w,center={1:(80,100,130),2:(275,100,325),3:(470,100,520),4:(665,90,710)}[slot]
    band=gray(frame[120:230])
    results=[]
    with np.load(ASSETS/"screen-regions.npz") as archive:
        refs=[(selected,archive[f"locate_{slot}_{int(selected)}"]) for selected in (True,False)]
    for selected,t in refs:
        response=cv2.matchTemplate(band,t,cv2.TM_CCOEFF_NORMED)
        _,score,_,(left,_) = cv2.minMaxLoc(response)
        target=center+left-x
        if score>.92 and 40<=target<=732:
            results.append(dict(x=int(target),selected=selected,score=float(score)))
    return max(results,key=lambda r:r["score"]) if results else None
