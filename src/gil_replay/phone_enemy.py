"""Offline enemy-card recognition for calibrated 772x360 BGR frames.

Templates are cropped from r1a, r2cpost, r3a and r4a. Recognition is
conservative and requires confirmation on other opponents and resolutions.
"""
import base64
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .digit_reader import match_digit, match_digit_variants
from .visual_preprocessing import FrameFeatures, features, roi_quality


def observe_sequence(frames):
    """Combine independent enemy readings without guessing changing HP.

    A changed layout or living-slot mapping makes positional HP incomparable.
    Keep those readings unknown until the next stable observation.
    """
    rows = [observe(frame) for frame in frames]
    unknown: dict[str, Any] = dict(foe=[], enemy_target=None, count=None, barriers=[])
    if len(rows) < 2:
        return unknown
    last = rows[-1]
    if any((r.get("count"), r.get("living_slots"), r.get("layout")) !=
           (last.get("count"), last.get("living_slots"), last.get("layout")) for r in rows):
        return unknown
    if last.get("count") is None or not last.get("foe"):
        return unknown
    result = dict(last)
    for key in ("foe", "barriers"):
        values = [r.get(key) or [] for r in rows]
        if any(len(v) != len(values[-1]) for v in values):
            result[key] = [None] * len(values[-1])
        else:
            result[key] = [v[0] if all(x == v[0] for x in v) else None
                           for v in zip(*values, strict=False)]
    targets = [r.get("enemy_target") for r in rows]
    result["enemy_target"] = targets[0] if all(t == targets[0] for t in targets) else None
    return result

DIGITS = [[6,"iVBORw0KGgoAAAANSUhEUgAAAA0AAAARCAAAAAAjlHlAAAAA+UlEQVQIHQHuABH/AYwGBvYLBuv1Ah9D/8oBj/4DAQXr/gv5/z4l+gGaAfzi5yHSMQf9DDwSAbD9uB9X6ZYqDAQJESYBvLEdZr2wJw8DAREd/wGh5m25oxUVHQcCDC78AXpbIJwRAPDXIB8hJfABbYr+qfcTTt6TTC0M8AGVZ+CHU7VkKpIWQQL3AZBr35Zp0ftZrd5LCvwBaozrjFi3UC2ZHx4M+AF7MEmv7QxY2Z5WEA/dAbrHCzgAAN3UPBQLBsUB4v/00OsGM/4BAwji4QHzAfn3Ag717wIG49gFAeMU+/wCCPvw/e/S+s8B2QENDgQA+OPp6OrM0C6GaVKLs2Q6AAAAAElFTkSuQmCC"],[3,"iVBORw0KGgoAAAANSUhEUgAAAA0AAAARCAAAAAAjlHlAAAAA+UlEQVQIHQHuABH/AYgFB/X1/vr/BCZE/9EBhf0E/vMHAfr/BUIm+gF87ewpDunmFgv/E0ETAWgKZA3kIOSdCA8IHDABVnAJkgYRdtuUJQUdCgFTYb/8GdGCDIEg/h4IAXL16Br8GHK5vyf/FhEBhv7WSTEa6YoNJAUPEAGF9evlAkJm6IQwFAYNAV9OvwUZ0YAbgSITAgsBW5mpzRPighN1PgcFAwFmPk202Eoys69SAwrrAZLGOykB/szmMxIFAtIBrvDw3f8CLRcCBAng7gG7+vgC/gEJ/gQF7uIRAa8Q/f36AQgD/uznCdYBv+sICf//Affu9PnV2eYQZEjcT0AHAAAAAElFTkSuQmCC"],[2,"iVBORw0KGgoAAAANSUhEUgAAAA0AAAARCAAAAAAjlHlAAAAA+UlEQVQIHQHuABH/AYMKDvfr/PsCCCVC+acBiv8F+/r+/PoBCUkd9AGF+P/y7QQZBf0AGEYMAX3n90YbAMnZEw0FJDMBavR39bcMY82bJwUXGgFdSU9yDeVoOHIPChoOAU5lDZI31l0/cREMEhgBcO0ADggNbN6TLwQPFgGM+vPrKGDUqRgSCQkRAZXn6VUpneAdEgYTAg4BjNpvHYj8EfvoLRj/DQF3NFLxoPwBDsojKgQDAVZ2GQD8/wH/hzMYCecBe+UAAQD/Af8ERBP81AG69vkDAv4J/gAHBN36AbYI+P7+/goCAv3l8f4BtPsMBP39Bv/26ff0sRjMY2OV7otKAAAAAElFTkSuQmCC"],[4,"iVBORw0KGgoAAAANSUhEUgAAAA0AAAARCAAAAAAjlHlAAAAA+UlEQVQIHQHuABH/AYUGB/r2+fz8BRpBDeIBhfwGAfz8APj/By81/QF++wj56iD25BsCCD8bAXkCB+UVbOKLLP8DHSUBdwjy/0pC24EuAP4XDgF8AONQ3XDcgy4A+xgQAYLnJwjHnN2FLgIAEhMBdQFAnAue3YUvBAUODwFhX+PUEHTnmxLrIAwOAYJz+PwDEP/w/4UlFwwBYRgBABRt6JYCBCcKCQGE/P7185fahC0jBgX7AaIDAezQTNgFKP8EAt8Brvr//t3qGiUIAgjv4QG6/vYB/wEGAAUB9d8LAawP/v39AAYCAfHoAOcBx+cBB/4AAfv17/rX2Hw7ZFq79APQAAAAAElFTkSuQmCC"],[1,"iVBORw0KGgoAAAANSUhEUgAAAA0AAAARCAAAAAAjlHlAAAAA+UlEQVQIHQHuABH/AYIKDvfr/PsBCSZB+aYBiAAF+/r+/fkBCUoc9AGD+QcE9ej9HfsAGEcLAXv7APP7Kc0p//sFJDQBdvADRzr+eiQD+gEXGgF72xM6V+96JgL/+RoOAYH/9uCb+HsnAwD6ExgBhgD+05r3fCkCAf8QFgGK+v7Vmvd8KwMBCAoQAZP4+tKa93woAgYUAg4BnPn3zJn4fCoJDgn+DgGf//bEmfV9PwkI/QMDAaAF972Ty6hNCAD9CuYBqf3/xhbiOxYA/gj91AG49/nwBA8I/wAIBNz6AbUI+P7+/wkCAv7k8f8BsvsNBfz+BQD26Pf0r7uZb1d5rqr9AAAAAElFTkSuQmCC"]]
BARRIERS = [[1,"iVBORw0KGgoAAAANSUhEUgAAABEAAAARCAAAAAAeBhgmAAABB0lEQVQYGQXBPU8CQRAA0JnbW5ZDlBAKKyujhb2/3B9g1ELBAhMLTIwWRASFO+Hu9vZrdsf3cNYtFDoseqZxgQxGfHJLQDgeYCpLaz0Q3tOWxkUGQYD7OrgQ8M7t1CRnOpxIMt+lt3gbNsMJYOhUwXb1Zzt8NJUaJ0qUlNqvrK/xmSkqrXOAVDS/hhqcSw5ct1KRLdqtDRbniLxnEp5zuWt6PwlfMu1tlgsP0vZH7TThq1i3zEe9xHovz93U4CKu6xizvrI7Ey/VzOC7c13QdcqC8+Zq+BDwIwC6UhN7X9XXoxuFnwnBlkYOyFVvZ2F1gUtINtMkhuD1RqdTgesUPUQUgYEBooB/C765Sz5XL94AAAAASUVORK5CYII="],[2,"iVBORw0KGgoAAAANSUhEUgAAABEAAAARCAAAAAAeBhgmAAABCElEQVQYGRXBS0vDQBQG0PtN86itKRhRwYWCCxHB/79RKBSr4KILUXBRtA8laTWkSZPO686o52AsXoks+gkVdcviuMTIfe7EXhIJYatMaaExNGWVDkKnKPZquXIGd7xSZ7HgMtwnLj9ki1u800kitBRxxHmuGgz9XB0N2MH7GNm3UngwM5WkGsJGDnltFB7tUnZT9hHpjs22hvBEedXrhWRcIHSi1AsmVOUxupH3kKdmcTnCM20KrYNBgKY4X7nre7y5bdXoXSfyTUUHF/UYU4aXm7Vl4k16M5lazLUI5E9L7Fx1dTjTX8is96apw16wW/c9iwXWni1bGwiQkswBUJBj5/8Qgf79Ak/LrOzHZgEUAAAAAElFTkSuQmCC"]]
CLEAR = ["iVBORw0KGgoAAAANSUhEUgAAABEAAAARCAAAAAAeBhgmAAABMElEQVQYGQXBXUvCUBgA4PNubnPTbVkTLcgo+iCKon/Vj/Gmn9BFd0V0ERXSRRF0YWHI1BQ/ygyMycwdd9rHOTs9DwyjciZI9IMwW/fSolgj8EHrMm6UNAbJZEfq3PrQh6pOeMxSDFnA7no+dNCljPKiJkCUmnr2jwLv3qm0lVuTnAIa/TYxY9CgV+6htUjb26o/qcWxB3Zst/aW2DBIlzSn5+E51JPBy76hJ41dhbjfY+zDW+rz5ihTELAOLmnP5gHUsq3Kes40BT6fhl1MInjVz/vGphELVKbd2V+AoMo71wuWZIUSccbYoCY8BwWMHwYJRbLjmwZH8OSurtgnDlJ4EKolhDjch3k6fawox+rFqKgikcDZRvQl+koxixKAKLGaUF5O+1zREEcCaAJTxH9+V52ZPXc1EQAAAABJRU5ErkJggg==","iVBORw0KGgoAAAANSUhEUgAAABEAAAARCAAAAAAeBhgmAAABMklEQVQYGQXByU7CQBgA4PmHUkQpbWlZJEiVmIjBow/mg3g38cSBq5p48oCYEFckuBKCiWwBq1IWu9AWOozfB03+wIy5ofC+vza2OX3+DQ2+ION3nENL7g3lnIcG1PnKIjIywh5e+FaFwZkOr0JxsunOfQHwWLJSfzLgWTwkclqMAcB42tZGGGrCkR3fXg9OnA2v99PyXKhGLl/2Qkp3iuLpvtYhU3gUPy+yQWUymqdFdfZhGnAvD0531lJ+042Rnt3SLbiTjTyfZSUM9M/6Ug0LbhL3JS4jYh7MGWoatgPXwlWZ51JRDETv/iJCoMygcx51qYgNRzUkFkHJS8jD4zYFSmeuFEYIilZcGhQqUQVpnYACCMGJFFKJNtza9ZvVFs4kbyGfZPqU4ThKGR+LFtzyH22Vk24UstAJAAAAAElFTkSuQmCC"]
LAYOUTS = ((358,), (321, 399), (280, 358, 437))
FOUR_EDGES = (233, 308, 390, 464, 541)
FOUR_HP_X = (241, 320, 400, 479)


@lru_cache(maxsize=1)
def four_digits():
    root = Path(__file__).resolve().parent / 'assets' / 'phone' / 'fixtures'
    files={1:('maziyar-hp1.png',),3:('maziyar-hp3.png',),
           4:('maziyar-hp4.png','maziyar-hp4-alt.png','timaeus-hp4.png','timaeus-hp4-active.png'),
           6:('maziyar-hp6.png',),8:('timaeus-hp8.png',)}
    return {n:[cv2.imread(str(root/name),cv2.IMREAD_GRAYSCALE) for name in names]
            for n,names in files.items()}


def four_geometry(gray):
    """Confirm all four card borders before any HP template is considered."""
    edges = np.abs(np.diff(gray[38:158].astype(np.int16), axis=1)).mean(axis=0)
    strengths = sorted(float(edges[x-10:x+11].max()) for x in FOUR_EDGES)
    # Four strong borders corroborate a lower-contrast fifth edge.
    return strengths[0] >= 25 or (strengths[0] >= 22 and strengths[1] >= 32)


def four_slot(gray, x):
    refs=four_digits()
    if any(t is None for choices in refs.values() for t in choices):
        return dict(hp=None,target=None,confidence=0)
    readings=[]
    for y in (50,66):
        scores=sorted(((max(score(gray,x,y,t,margin=4) for t in choices),n)
                       for n,choices in refs.items()),reverse=True)
        readings.append((scores[0][0],scores[0][1],scores[0][0]-scores[1][0]))
    y_index=0 if readings[0][0]>readings[1][0] else 1
    best,n,margin=readings[y_index]
    hp=n if best>=.60 and margin>=.12 else None
    target=(y_index==1) if abs(readings[0][0]-readings[1][0])>=.25 else None
    return dict(hp=hp,target=target,confidence=best)


@lru_cache(maxsize=1)
def templates():
    def decode(s):
        return cv2.imdecode(np.frombuffer(base64.b64decode(s), np.uint8),
                            cv2.IMREAD_GRAYSCALE)
    # Additional HP glyphs from the existing calibrated digit strip.
    strip = cv2.imread(str(Path(__file__).resolve().parent / "assets" / "phone" / "hp6.png"), cv2.IMREAD_GRAYSCALE)
    extra = []
    if strip is not None and strip.size % (15 * 19) == 0:
        labels = list(range(1, 13)) + [5, 10, 9, 3, 7, 6, 2, 8, 4, 1]
        extra = [(n, t) for n, t in zip(labels, strip.reshape(-1, 15, 19), strict=False)
                 if n not in (1, 2, 3, 4, 6)]
    # Opponent-side glyphs calibrated independently of allied HP.
    for label in (2, 3, 6, 11, 12):
        path = Path(__file__).parent / "assets" / "phone" / f"enemy{label}.png"
        if path.is_file():
            tile = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if tile is not None:
                extra.append((label, tile))
    tile = cv2.imread(str(Path(__file__).parent / 'assets' / 'phone' / 'albedo-hp11.png'), 0)
    if tile is not None:
        extra.append((11, tile))
    # Enemy badge crops from an independently observed high-HP NPC encounter.
    root=Path(__file__).resolve().parent / 'assets' / 'phone'
    for label,name in ((20,'enemy20-kenki'),(19,'enemy19-active'),(17,'enemy17-standby'),
                       (14,'enemy14-active'),(16,'enemy16-active'),(13,'enemy13-active'),
                       (6,'enemy6-standby'),(6,'enemy6-active'),
                       (9,'enemy9-active'),(9,'enemy9-standby')):
        tile=cv2.imread(str(root/(name+'.png')),cv2.IMREAD_GRAYSCALE)
        if tile is not None:
            extra.append((label,tile))
    return ([(n, decode(s)) for n, s in DIGITS] + extra,
            [(n, decode(s)) for n, s in BARRIERS],
            [decode(s) for s in CLEAR])


def score(gray, x, y, template, margin=3):
    h, w = template.shape
    tile = gray[y-h//2-margin:y+h//2+margin+1,
                x-w//2-margin:x+w//2+margin+1]
    if tile.shape[0] < h or tile.shape[1] < w:
        return 0.0
    return float(cv2.matchTemplate(tile, template, cv2.TM_CCOEFF_NORMED).max())


def barrier_at(gray, x, y):
    """Read the shield marker independently of HP. Unknown is not zero."""
    _, barriers, clear = templates()
    positive=sorted(((score(gray,x+3,y,t),v) for v,t in barriers),reverse=True)
    clear_score=max(score(gray,x+3,y,t) for t in clear)
    bs,bv=positive[0]
    if bs>=.78 and bs-positive[1][0]>=.04 and bs-clear_score>=.06:
        return bv
    if clear_score>=.78 and clear_score-bs>=.06:
        return 0
    return None


def slot(gray, x):
    digits, _, _ = templates()
    choices = []
    for y in (50, 66):
        by_label: dict[int, float] = {}
        for n, t in digits:
            by_label[n] = max(by_label.get(n, 0), score(gray, x, y, t))
        ranked = sorted(((v, n) for n, v in by_label.items()), reverse=True)
        best, n = ranked[0]
        choices.append((best, n, y, best - ranked[1][0]))
    best, n, y, gap = max(choices)
    if best < .68:
        return None
    # Presence can be clearer than the digit, so preserve an unknown HP.
    hp = n if best >= .75 and gap >= .035 else None
    other = next(c[0] for c in choices if c[2] != y)
    target = (y == 66) if best - other >= .07 else None
    barrier=barrier_at(gray,x,y+86)
    return dict(hp=hp, target=target, barrier=barrier, confidence=best)


@lru_cache(maxsize=1)
def knockout_icon():
    path = Path(__file__).parent / "assets" / "phone" / "enemy-ko.png"
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Missing reference image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def knockout(frame, x):
    tile = frame[67:118, x-25:x+26]
    # Ignore the differing portrait underneath the red defeat emblem.
    def red(a):
        return (a[:, :, 0].astype(np.int16) - a[:, :, 1] > 55).astype(np.uint8)
    return cv2.matchTemplate(red(tile), red(knockout_icon()), cv2.TM_CCOEFF_NORMED).max() >= .90


@lru_cache(maxsize=1)
def oceanid_reference():
    path = Path(__file__).parent / 'assets' / 'phone' / 'oceanid-board.png'
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Missing reference image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@lru_cache(maxsize=1)
def oceanid_badge_reference():
    path = Path(__file__).parent / 'assets' / 'phone' / 'oceanid-board-40.png'
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Missing reference image: {path}")
    return image[57:74,348:369]


def badge_glyph(tile, side):
    """Remove broad lighting changes before comparing individual glyphs."""
    detail = features(tile, "number")
    return detail[3:15,2:11] if side == 0 else detail[3:15,11:20]


@lru_cache(maxsize=1)
def oceanid_glyphs():
    ref = cv2.cvtColor(oceanid_reference(), cv2.COLOR_RGB2GRAY)[57:74,348:369]
    refs = [(45,ref),(40,oceanid_badge_reference())]
    refs += [(n,t) for n,t in templates()[0] if t.shape == (17,21)]
    digits: dict[int, list[np.ndarray]] = {}
    for n,t in refs:
        for side,digit in enumerate(divmod(n,10)):
            digits.setdefault(digit, []).append(badge_glyph(t,side))
    return digits


def oceanid_hp(gray):
    tile = gray[57:74,348:369]
    digits = oceanid_glyphs()
    readings = []
    for side in (0,1):
        sample = badge_glyph(tile,side)
        reading = match_digit(sample, digits, min_score=-1, min_margin=0)
        readings.append((reading.digit, reading.score, reading.margin))
    tens, units = readings
    if (tens[0] in (1,2,3,4) and units[0] is not None and tens[1] >= .55 and tens[2] >= .10 and
            units[1] >= .50 and units[2] >= .06):
        assert tens[0] is not None
        value = 10*tens[0]+units[0]
        if value <= 45:
            return value
    single: dict[int, float] = {}
    for n,t in templates()[0]:
        if 1 <= n <= 9:
            single[n] = max(single.get(n,0),score(gray,358,66,t,margin=2))
    ranked = sorted(((v,n) for n,v in single.items()),reverse=True)
    return ranked[0][1] if ranked[0][0] >= .80 and ranked[0][0]-ranked[1][0] >= .05 else None


def oceanid_observation(frame):
    """Read the boss only with its header, Hydro marker and card border."""
    from . import phone_widgets as widgets
    ref = oceanid_reference()
    if (not all(widgets.same_region(frame,ref,box) > .93 for box in
                ((45,8,140,34),(375,38,23,15))) or
            widgets.same_region(frame,ref,(358,55,55,3)) < .90):
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    hp = oceanid_hp(gray)
    if hp is None:
        badge = gray[57:74,348:369]
        # Preserve an unreadable HP value when the boss and its badge remain
        # visible. A blank or obscured badge cannot establish a target.
        if badge.std() < 25 or np.count_nonzero(badge > 200) < 8:
            return dict(foe=[],enemy_target=None,count=None,barriers=[])
    return dict(foe=[hp],enemy_target=0,count=1,barriers=[None],layout='oceanid_fury')


def single_card_geometry(gray):
    """Require a centered card rim and no neighboring card rims."""
    def edge(x):
        strip=gray[78:130,x-4:x+5].astype(np.float32)
        return float(np.abs(np.diff(strip,axis=1)).mean(axis=0).max())
    return (float((gray[55:57,370:408]>130).mean())>=.75 and
            float((gray[78:130,354:356]>130).mean())>=.75 and
            edge(354)>=15 and all(edge(x)<15 for x in (276,433)))


@lru_cache(maxsize=1)
def active_badge_reference():
    path=Path(__file__).parent/'assets'/'phone'/'enemy-badge-tens-2.png'
    tile=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    return tile if tile is not None and tile.shape==(17,21) else None


@lru_cache(maxsize=1)
def single_tens_reference():
    """A second observed rendering of the leading 2, isolated from the card."""
    tile=active_badge_reference()
    return badge_glyph(tile,0) if tile is not None else None


def active_badge_visible(gray):
    """Match the badge outline independently of the number inside it."""
    ref=active_badge_reference()
    if ref is None:
        return False
    tile=gray[57:74,348:369]
    if tile.shape!=ref.shape:
        return False
    mask=np.zeros(ref.shape,dtype=bool)
    mask[:3,:]=mask[-3:,:]=True
    mask[:,:2]=mask[:,-2:]=True
    a,b=tile[mask].astype(np.float32),ref[mask].astype(np.float32)
    if a.std()<8 or b.std()<8:
        return False
    return float(np.corrcoef(a,b)[0,1])>=.72


def single_badge_hp(gray):
    """Read a two-digit active badge using independently matched glyphs."""
    quality = roi_quality(gray, (348, 57, 21, 17))
    if quality.clipped or quality.contrast < 2:
        return None
    detail = FrameFeatures(gray).get((348, 57, 21, 17), "number")
    digits=oceanid_glyphs()
    result=[]
    for side in (0,1):
        refs_by_digit={n:list(refs) for n,refs in digits.items()}
        extra=single_tens_reference() if side==0 else None
        if extra is not None:
            refs_by_digit.setdefault(2,[]).append(extra)
        samples=[]
        for dy in range(-2,3):
            for dx in range(-2,3):
                x=(2 if side==0 else 11)+dx
                y=3+dy
                sample=detail[y:y+12,x:x+9]
                if sample.shape==(12,9):
                    samples.append(sample)
        reading = match_digit_variants(samples, {n: refs for n, refs in refs_by_digit.items()
                                                  if side or n > 0},
                                       min_score=.68, min_margin=.12)
        if reading.digit is None:
            return None
        result.append(reading.digit)
    return 10*result[0]+result[1]


def observe(frame):
    """Return foe HP, target index, count and barriers; unknown values are None."""
    unknown: dict[str, Any] = dict(foe=[], enemy_target=None, count=None, barriers=[])
    if not isinstance(frame, np.ndarray) or frame.shape != (360, 772, 3) or frame.dtype != np.uint8:
        return unknown
    special = oceanid_observation(frame)
    if special is not None:
        return special
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    if single_card_geometry(gray) and active_badge_visible(gray):
        badge=slot(gray,358)
        hp=badge['hp'] if badge and badge['target'] is True else None
        if hp is None:
            hp=single_badge_hp(gray)
        # The active target is known even when its number is unreadable.
        return dict(foe=[hp],enemy_target=0,count=1,barriers=[barrier_at(gray,358,152)],
                    layout='single_badge')
    # A reaction glow may erase a border. Check all four HP badges before
    # interpreting the two central cards as a standalone pair.
    badges = [slot(gray, x) for x in FOUR_HP_X]
    strong = [s is not None and s['hp'] is not None and s['target'] is not None
              and s['confidence'] >= .80 for s in badges]
    slots = [badge if ok else four_slot(gray, x)
             for x, badge, ok in zip(FOUR_HP_X, badges, strong, strict=False)]
    complete = all(s['hp'] is not None and s['target'] is not None
                   and s['confidence'] >= .80 for s in slots)
    if four_geometry(gray) or complete:
        targets=[i for i,s in enumerate(slots) if s['target'] is True]
        target=(targets[0] if len(targets)==1 and
                all(s['target'] is not None for s in slots) else None)
        return dict(foe=[s['hp'] for s in slots],enemy_target=target,
                    count=4,barriers=[None]*4,layout='four_geometry')
    if sum(strong) >= 3:
        return unknown
    # Defeated characters stay in place. Count only surviving cards, in order.
    out = [knockout(frame, x) for x in (307, 386, 464)]
    if any(out):
        live = [slot(gray, x) for x, dead in zip((280, 358, 437), out, strict=False) if not dead]
        if not live or any(s is None for s in live):
            return unknown
        targets = [i for i, s in enumerate(live) if s["target"] is True]
        target = targets[0] if len(targets) == 1 and all(
            s["target"] is not None for s in live) else None
        return dict(foe=[s["hp"] for s in live], count=len(live),
                    enemy_target=target, barriers=[s["barrier"] for s in live],
                    living_slots=[i for i, dead in enumerate(out) if not dead])
    layouts = []
    for xs in LAYOUTS:
        slots = [slot(gray, x) for x in xs]
        if all(s is not None for s in slots):
            layouts.append((sum(s["confidence"] for s in slots) / len(slots), slots))
    if not layouts:
        return unknown
    # A confirmed three-card row already contains the single-slot geometry.
    if any(len(row) == 3
           and sum(s["target"] is True for s in row) == 1
           and all(s["target"] is not None for s in row) for _, row in layouts):
        layouts = [item for item in layouts if len(item[1]) != 1]
    layouts.sort(key=lambda item: item[0], reverse=True)
    if len(layouts) > 1 and layouts[0][0] - layouts[1][0] < .08:
        return unknown
    slots = layouts[0][1]
    targets = [i for i, s in enumerate(slots) if s["target"] is True]
    target = targets[0] if len(targets) == 1 and all(s["target"] is not None for s in slots) else None
    result: dict[str, Any] = dict(foe=[s["hp"] for s in slots], enemy_target=target,
                count=len(slots), barriers=[s["barrier"] for s in slots])
    if len(slots)==1 and target==0:
        if not single_card_geometry(gray) or not active_badge_visible(gray):
            return unknown
        # The active badge establishes a single target independently of its
        # name. HP may remain unknown when the glyph is ambiguous.
        result['layout']='single_badge'
    return result

