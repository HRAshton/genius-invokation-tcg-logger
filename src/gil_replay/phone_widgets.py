"""Calibrated RGB observations for legacy phone UI widgets.

These are local layout hypotheses. Callers must establish the screen context
before using slot-level readings. None denotes missing or ambiguous evidence.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).parent / "assets" / "widgets"

@lru_cache(maxsize=32)
def template(name, color=False):
    return cv2.imread(str(ASSETS / (name + ".png")),
                      cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)

def valid(frame):
    return isinstance(frame, np.ndarray) and frame.shape == (360, 772, 3) and frame.dtype == np.uint8

def gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

def correlation(image, ref):
    if ref is None or image.size == 0 or image.shape[0] < ref.shape[0] or image.shape[1] < ref.shape[1]:
        return -1.0
    if float(ref.std()) < 1e-6:
        return -1.0
    return float(cv2.matchTemplate(image, ref, cv2.TM_CCOEFF_NORMED).max())

def same_region(frame, reference, box):
    if not valid(frame) or not valid(reference):
        return -1.0
    x,y,w,h=box
    return correlation(gray(frame[y:y+h,x:x+w]), gray(reference[y:y+h,x:x+w]))

def active_turn(frame):
    if not valid(frame):
        return None
    r,g,b=frame[165:194,50:76].mean((0,1))
    return bool(r>158 and g>106 and r-b>70)

def turn_indicator(frame):
    if not valid(frame):
        return None
    g=gray(frame)
    return bool(active_turn(frame) and (
        correlation(g[155:204,41:87],template("hourglass"))>.74 or
        correlation(g[155:204,41:87],template("pvp-hourglass"))>.88))

def end_prompt(frame):
    return bool(valid(frame) and correlation(gray(frame)[161:200,94:234],template("end"))>.83)

def roll_screen(frame):
    return bool(valid(frame) and correlation(gray(frame)[48:100,250:522],
                  cv2.resize(template("roll"),(251,39)))>.65 and frame[298:310,404:425].mean()>170)

def victory(frame, reference=None):
    if not valid(frame):
        return None
    g=gray(frame)
    ref=template("win-header")
    if correlation(g[32:84,310:461],ref)>.93:
        return True
    if not valid(reference):
        return None
    return all(same_region(frame,reference,b)>.93 for b in
               ((324,140,124,32),(207,303,166,34),(398,303,169,34)))

def card_panel(frame):
    if not valid(frame):
        return False
    g=gray(frame)
    top=correlation(g[40:48,149:175],template("panel-top"))
    bottom=correlation(g[245:257,149:175],template("panel-bottom"))
    # The top edge blends with the table, including during our action turn.
    return bool(top>.88 and bottom>.94 and
                (top>.94 or float(g[75:235,163:298].mean())<75))


@lru_cache(maxsize=1)
def _character_detail_anchors():
    with np.load(ASSETS / "character-detail-anchors.npz", allow_pickle=False) as data:
        return [(box, data[str(i)].copy()) for i, box in enumerate((
            (168,40,128,5),(299,51,6,225),(164,283,133,5),(159,55,5,220)))]


def character_detail_panel(frame):
    """Recognize the fixed frame around a character's expanded skill list."""
    if not valid(frame):
        return False
    for index, ((x,y,w,h),ref) in enumerate(_character_detail_anchors()):
        crop=frame[y:y+h,x:x+w]
        difference=np.abs(crop.astype(np.int16)-ref.astype(np.int16)).mean()
        # The narrow left edge has little contrast. Its pixel difference is
        # stable even when its grayscale correlation varies with the board.
        if index==3:
            if difference>=5:
                return False
        elif difference>=15 or correlation(gray(crop),gray(ref))<=.90:
            return False
    return True

@lru_cache(maxsize=1)
def forced_fatui_reference():
    path=ASSETS.parent / "phone" / "fixtures" / "forced-fatui-panel.png"
    image=cv2.imread(str(path))
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB) if image is not None else None


def forced_fatui_modal(frame):
    """Recognize the calibrated detail overlay that hides the turn indicator."""
    ref=forced_fatui_reference()
    return bool(valid(frame) and valid(ref) and all(
        same_region(frame,ref,box)>.93 for box in
        ((159,48,141,205),(686,294,34,36),(449,254,30,27))))


def forced_selection(frame):
    if not valid(frame) or not (turn_indicator(frame) or forced_fatui_modal(frame)):
        return None
    if correlation(gray(frame)[294:330,686:720],template("confirm"))<.90:
        return None
    dead=[]
    selected=[]
    for i,x in enumerate((307,386,465)):
        tile=frame[245:280,x-15:x+15].astype(np.int16)
        if ((tile[:,:,0]-tile[:,:,1])>55).mean()>.5:
            dead.append(i)
        if ((tile[:,:,1]-tile[:,:,2])>55).mean()>.5:
            selected.append(i)
    if dead and not selected:
        ref = cv2.imread(str(ASSETS.parent/"phone/fixtures/forced-agent-selected.png"))
        if ref is not None and same_region(frame,ref[:,:,::-1],(270,172,232,17))>.95:
            mark=ref[253:282,450:479,::-1]
            selected=[i for i,x in enumerate((307,386,465))
                      if correlation(frame[253:282,x-15:x+14],mark)>.75]
    if not dead or len(selected)!=1 or selected[0] in dead:
        return None
    return dict(living=[i for i in range(3) if i not in dead],selected=selected[0])

def defeated(frame,x):
    if not valid(frame) or not 15<=x<757:
        return None
    tile=frame[245:280,x-15:x+15].astype(np.int16)
    mask=(((tile[:,:,0]-tile[:,:,1])>55).astype(np.uint8)*255)
    return bool(mask.mean()/255>.65 and correlation(mask,template("defeated"))>.88)

def hp(frame_gray,x,y):
    if x<12 or y<10 or x+13>frame_gray.shape[1] or y+11>frame_gray.shape[0]:
        return None
    tile=frame_gray[y-10:y+11,x-12:x+13]
    if y==209 and correlation(tile,template("hp-active-3"))>.96:
        return 3
    if correlation(tile,template("hp-active-11"))>.96:
        return 11
    strip=template("hp-strip")
    if strip is None or strip.size%(15*19):
        return None
    labels=list(range(1,13))+[5,10,9,3,7,6,2,8,4,1]
    scores: dict[int, float] = {}
    for label,t in zip(labels,strip.reshape(-1,15,19), strict=False):
        scores[label]=max(scores.get(label,-1),correlation(tile,t))
    ranked=sorted(scores.items(),key=lambda item:item[1],reverse=True)
    if len(ranked)>1 and ranked[0][1]>.73 and ranked[0][1]-ranked[1][1]>.035:
        return ranked[0][0]
    return None

def energy(frame, x, capacity):
    if not valid(frame) or not 0<=capacity<=3 or not 2<=x<770:
        return None
    flags=[]
    for y in (213,225,237)[:capacity]:
        r,g,b=frame[y-2:y+3,x-2:x+2].mean((0,1))
        # Blue shields lift B on an otherwise bright golden energy pip.
        if r>214 and g>183 and (r-b>37 or (r>=230 and g>=205 and r-b>=25 and r-g>=12)):
            flags.append(1)
        elif r<202 and g<182:
            flags.append(0)
        else:
            return None
    return sum(flags) if flags==sorted(flags,reverse=True) else None

def own_status(frame,active_slot,centers=(307,386,465),hp_x=(280,358,437),
               energy_x=(338,415,493),capacities=(2,2,2)):
    if not valid(frame) or active_slot is None or not 0<=active_slot<len(centers):
        return None
    if not len(centers)==len(hp_x)==len(energy_x)==len(capacities):
        return None
    g=gray(frame)
    health=[0 if defeated(frame,c) else hp(g,hp_x[i],209 if active_slot==i else 225)
            for i,c in enumerate(centers)]
    return dict(us=health,energy=energy(frame,energy_x[active_slot],capacities[active_slot]))

def cryo_auras(frame,centers=(307,386,465)):
    if not valid(frame):
        return dict(slots=[None]*len(centers),active=None)
    rgb_refs={y:cv2.cvtColor(template(n,True),cv2.COLOR_BGR2RGB)
              for y,n in ((30,"aura-cryo"),(45,"aura-cryo-active"))}
    slots: list[str | None] = []
    active=[]
    for i,x in enumerate(centers):
        if not 6<=x<766:
            slots.append(None)
            continue
        found=[]
        for y,ref in rgb_refs.items():
            tile=frame[y-6:y+7,x-6:x+7]
            hsv=cv2.cvtColor(tile,cv2.COLOR_RGB2HSV)
            cyan=((hsv[:,:,0]>80)&(hsv[:,:,0]<105)&(hsv[:,:,1]>70)&(hsv[:,:,2]>120))
            if cyan.sum()>=75 and correlation(tile,ref)>.91:
                found.append(y)
        slots.append("C" if len(found)==1 else None)
        if found==[45]:
            active.append(i)
    return dict(slots=slots,active=active[0] if len(active)==1 else None)

def roll_selection(frame):
    if not valid(frame):
        return None
    yy,xx=np.indices((60,60))-30
    radius=np.hypot(yy,xx)
    ring=(radius>19)&(radius<31)
    selected=[]
    for i in range(8):
        x=274+74*(i%4)
        y=135+81*(i//4)
        crop=frame[y-30:y+30,x-30:x+30]
        fraction=((crop[:,:,1]>190)&(crop[:,:,0]>212))[ring].mean()
        if fraction>.055:
            selected.append(i+1)
        elif fraction>.024:
            return None
    return selected

def tuning_prompt(frame):
    if not valid(frame):
        return False
    return bool(correlation(gray(frame)[285:323,339:450],template("tune"))>.90
                and (frame[9:30,709:731,0]>200).mean()>.25)

def skill_row(frame):
    """Return a calibrated legacy skill-row index, without assigning a character ID."""
    if not valid(frame) or not turn_indicator(frame) or end_prompt(frame):
        return None
    g=gray(frame)
    row=g[296:321,555:715]
    strip=template("skills")
    portraits=template("portraits")
    if strip is None or strip.size!=3*25*160 or portraits is None or portraits.size!=3*45*36:
        return None
    strips=strip.reshape(3,25,160)
    portraits=portraits.reshape(3,45,36)
    scores=[]
    for i,t in enumerate(strips):
        scores.append(min(correlation(row[:,x:x+25],t[:,x:x+25])
                          for x in range(0 if i==0 else 45,136,45)))
    if max(scores)<.72:
        candidates=[]
        for i,t in enumerate(strips):
            x=307+79*i
            corr=correlation(g[201:256,x-22:x+22],portraits[i])
            icons=sum(correlation(row[:,j:j+25],t[:,j:j+25])>.77
                      for j in range(0 if i==0 else 45,136,45))
            if corr>.78 and icons>=2:
                candidates.append(i)
        return candidates[0] if len(candidates)==1 else None
    ranked=np.argsort(scores)[::-1]
    return int(ranked[0]) if scores[ranked[0]]-scores[ranked[1]]>.04 else None

def hand_overlay(frame):
    from .card_vision import center, expanded
    if not valid(frame):
        return False
    for n in range(4,9):
        xs=[center(n,j) for j in range(1,n+1)]
        if any(x<21 or x>750 for x in xs):
            continue
        edges=sum(float(frame[259:263,x-20:x+21].min(2).max(0).mean())>158 and
                  float(frame[259:263,x-20:x+21].min(2).max(0).mean() -
                        frame[250:254,x-20:x+21].min(2).max(0).mean())>40 for x in xs)
        if edges==n:
            return True
    return any(expanded(frame,n) for n in range(1,7))


def portrait_matches(frame,index,threshold=.77):
    if not valid(frame) or index not in (0,1,2):
        return False
    x=307+79*index
    strip=template("portraits")
    if strip is None or strip.size!=3*45*36:
        return False
    return correlation(gray(frame)[201:256,x-22:x+22],strip.reshape(3,45,36)[index])>=threshold

def legacy_dice(frame,palette):
    if not valid(frame):
        return None
    result=[]
    gap=False
    for y in range(83,255,19):
        r,g,b=frame[y-3:y+3,716:724].mean((0,1))
        if max(r,g,b)<116 and b<95:
            gap=True
            continue
        distance,key=min((float(np.linalg.norm(np.array([r,g,b])-value)),key)
                         for key,value in palette.items())
        if gap or distance>30:
            return None
        if distance>21:
            # H.264 brightness changes preserve inter-channel differences.
            scores=sorted((float(np.std(np.array([r,g,b])-v)),k) for k,v in palette.items())
            if scores[0][1]!=key or scores[0][0]>7 or scores[1][0]-scores[0][0]<12:
                return None
        result.append(key)
    return "".join(result)

def switch_confirmation(frame,x):
    if not valid(frame) or x not in (307,386,465):
        return None
    score=correlation(gray(frame)[255:291,598:740],template("switch"))
    selected=float((frame[235:287,x-22:x+22,0]>230).mean())
    return dict(verified=score>=.88 and selected>=.22,score=score,selected=selected)

def energy_confirmation(frame):
    return bool(valid(frame) and frame[299:318,693:712,0].mean()>=142)

def charged_slot(frame,x,ys):
    if not valid(frame):
        return None
    return all((lambda rgb: rgb[0]>=215 and rgb[1]>=180 and rgb[0]-rgb[2]>=40)(
        frame[y-2:y+3,x-2:x+3].mean((0,1))) for y in ys)

def skill_confirmation(before,after,x):
    if not valid(before) or not valid(after) or x not in (567,612,657,702):
        return False
    return bool((after[9:30,709:731,0]>200).mean()>=.25 and
                (np.abs(after.astype(np.int16)-before.astype(np.int16))>32).mean()>=.09 and
                after[304:315,x-10:x+10,0].mean()>=145)

def settled_action_frame(frame):
    return bool(valid(frame) and (frame[298:318,553:716,0]>215).mean()>.065)

def region_changed(a,b,box,threshold=40,fraction=.035):
    if not valid(a) or not valid(b):
        return None
    x,y,w,h=box
    delta=np.abs(a[y:y+h,x:x+w].astype(np.int16)-b[y:y+h,x:x+w].astype(np.int16))
    return bool(delta.size and (delta.max(2)>threshold).mean()>fraction)

def card_aligned(frame,x):
    if not valid(frame) or not 19<=x<753:
        return None
    return frame[271:315,x-19:x+19].copy()

def card_unchanged(frame,x,ref):
    if not valid(frame) or ref is None or not 23<=x<749:
        return False
    region=frame[269:317,x-23:x+23]
    score=correlation(region,ref)
    if score<=.91:
        return False
    _,_,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(region,ref,cv2.TM_CCOEFF_NORMED))
    aligned=region[v:v+ref.shape[0],u:u+ref.shape[1]]
    return bool(np.abs(aligned.astype(np.int16)-ref).mean()<=19)

def reroll_changed(a,b,index):
    if not 0<=index<8:
        return None
    x=274+74*(index%4)
    y=135+81*(index//4)
    if not valid(a) or not valid(b):
        return None
    delta=np.abs(a[y-30:y+30,x-29:x+30].astype(np.int16)-
                 b[y-30:y+30,x-29:x+30].astype(np.int16))
    return bool((delta>40).mean()>=.08)
