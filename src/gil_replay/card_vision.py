"""RGB-only card geometry and identity matching. References are supplied by the caller.

Artwork ownership and catalog provenance remain with the reference provider.
No game input or project-specific imports are used here.
"""
from typing import Any

import cv2
import numpy as np


def center(n, j):
    return round(442 + 75 * (j - (n + 1) / 2))

def possible(b, n):
    if b is None or b.shape != (360, 772, 3) or not 1 <= n <= 6:
        return False
    edge = center(n, n) + 36
    border = b[268:324, edge-4:edge+5].min(2).mean(0).max()
    outside = b[268:324, edge+6:edge+12].min(2).mean()
    return bool(border >= 135 and border-outside >= 34 and all(
        b[259:263, center(n,j)-20:center(n,j)+21].min(2).max(0).mean() >= 158
        for j in range(1,n+1)))

def expanded(b, n):
    return n > 0 and possible(b,n) and not any(possible(b,j) for j in range(n+1,7))

def match_face(frame, box, catalog, faces, visible=None, allowed=None, min_margin=.025):
    """Match a card face within its estimated full artwork rectangle.

    A partially covered hand card can supply the visible rectangle in frame
    coordinates. Ambiguous shared artwork is returned as unknown.
    """
    return _match_face(frame, box, catalog, faces, visible, allowed, min_margin, {})


def face_matcher(catalog, faces):
    """Reuse resized references within one scan of a single catalog and frame.

    Only immutable reference geometry is reused, never a frame or match result.
    Create a new matcher for each scan; do not retain it across catalog changes.
    """
    resized: dict[tuple[int, int, Any], np.ndarray] = {}

    def match(frame, box, visible=None, allowed=None, min_margin=.025):
        return _match_face(frame, box, catalog, faces, visible, allowed, min_margin, resized)

    return match


def editor_tile_obscured(frame, x):
    """Detect the editor's opaque unavailable-card banner in RGB frames."""
    if frame.shape[:2] != (360, 772) or x < 0 or x+69 > 772:
        return True
    band = frame[219:247, x+6:x+63].astype(np.float32)
    pale = (band.min(2) > 150) & ((band.max(2)-band.min(2)) < 65)
    red = (band[:, :, 0] > 160) & (band[:, :, 0] > 1.4*band[:, :, 1]) & (band[:, :, 0] > 1.4*band[:, :, 2])
    return bool(pale.mean() > .70 and red.mean() > .08)


def editor_face_matcher(catalog, faces, *, strip=False):
    """Match editor artwork using color-normalized detail, including dimmed tiles.

    References are immutable. Ambiguous shared art and weak matches stay unknown.
    """
    by_art: dict[Any, list[Any]] = {}
    for row in catalog.values():
        by_art.setdefault(row['art'], []).append(row['id'])
    size = (44, 76) if strip else (69, 118)
    ys, xs = (slice(13, 59), slice(4, 40)) if strip else (slice(20, 91), slice(6, 63))
    refs = []
    for art, ids in by_art.items():
        if art not in faces:
            continue
        ref = cv2.resize(faces[art], size, interpolation=cv2.INTER_AREA)[ys, xs].astype(np.float32)
        ref -= ref.mean((0, 1), keepdims=True)
        ref /= max(1.0, float(np.linalg.norm(ref)))
        refs.append((ids, ref))

    def match(frame, x):
        if (frame is None or frame.shape[:2] != (360, 772) or x < 0 or x+size[0] > 772
                or not strip and editor_tile_obscured(frame, x)):
            return None
        y = 55 if strip else 175
        sample = frame[y+ys.start:y+ys.stop, x+xs.start:x+xs.stop].astype(np.float32)
        sample -= sample.mean((0, 1), keepdims=True)
        sample /= max(1.0, float(np.linalg.norm(sample)))
        scores = sorted(((float((sample*ref).sum()), ids) for ids, ref in refs),
                        key=lambda item: item[0], reverse=True)
        if len(scores) < 2:
            return None
        (score, ids), (runner, _) = scores[:2]
        confident = ((score >= .78 and score-runner >= .018 or score >= .72 and score-runner >= .10) if strip else
                     score >= .78 and score-runner >= .10 or score >= .72 and score-runner >= .20)
        if len(ids) != 1 or not confident:
            return None
        return dict(id=ids[0], score=round(score, 3), margin=round(score-runner, 3))

    return match


def _match_face(frame, box, catalog, faces, visible, allowed, min_margin, resized):
    x, y, width, height = box
    if width < 24 or height < 40:
        return None
    left, t, r, b = visible or (x, y, x + width, y + height)
    left = max(left, x + 4, 0)
    t = max(t, y + 15, 0)
    r = min(r, x + width - 4, frame.shape[1])
    b = min(b, y + height - 4, frame.shape[0])
    if r - left < 14 or b - t < 25:
        return None
    sample = frame[t:b, left:r]
    dx, dy = left - x, t - y
    by_art: dict[Any, list[Any]] = {}
    for row in catalog.values():
        if allowed is None or row['id'] in allowed:
            by_art.setdefault(row['art'], []).append(row['id'])
    sample = sample.astype(np.float32)
    scores = []
    for art, ids in by_art.items():
        if art not in faces:
            continue
        key = (width, height, art)
        if key not in resized:
            resized[key] = cv2.resize(faces[art], (width, height), interpolation=cv2.INTER_AREA)
        ref = resized[key][dy:dy + b - t, dx:dx + r - left]
        if ref.shape != sample.shape:
            continue
        # Color error penalizes similar silhouettes with different artwork.
        error = float(np.abs(sample - ref.astype(np.float32)).mean()) / 255
        scores.append((error, ids))
    scores.sort(key=lambda item: item[0])
    if not scores:
        return None
    distance, ids = scores[0]
    margin = scores[1][0] - distance if len(scores) > 1 else 0
    if distance > .19 or margin < min_margin or len(ids) != 1:
        return None
    return dict(id=ids[0], distance=round(distance, 3), margin=round(margin, 3))


def expanded_boxes(frame, catalog=None, faces=None, *, matcher=None):
    """Locate the aligned bottom hand using its vertical card borders.

    Return no boxes when the border pattern is ambiguous.
    """
    if frame.shape[:2] != (360, 772):
        return []
    small=[n for n in range(1,7) if expanded(frame,n)]
    small_boxes=([(center(small[0],j)-34,261,68,116)
                  for j in range(1,small[0]+1)] if len(small)==1 else [])
    band = frame[280:350].astype(np.float32).min(2).mean(0)
    edge = band - (np.roll(band, 3) + np.roll(band, -3)) / 2
    peaks: list[int] = []
    for x in range(190, 691):
        if edge[x] < 27 or edge[x] < max(edge[x-3:x+4]):
            continue
        if peaks and x - peaks[-1] < 8:
            if edge[x] > edge[peaks[-1]]:
                peaks[-1] = x
        else:
            peaks.append(x)
    candidates = []
    for n in range(1, 11):
        for step in ([75] if n <= 6 else range(44, 76)):
            for first in peaks:
                if abs(first + (n-1)*step/2 + 37 - 445) > 12:
                    continue
                predicted=[first+i*step for i in range(n)]
                near=[min(peaks,key=lambda p:abs(p-x)) for x in predicted]
                missing=[abs(x-y)>6 for x,y in zip(predicted,near, strict=False)]
                if sum(missing) > (1 if n>=7 else 0):
                    continue
                xs=[x if miss else y for x,y,miss in zip(predicted,near,missing, strict=False)]
                if len(set(xs))!=n:
                    continue
                right = xs[-1] + 66
                if right >= 765:
                    continue
                right_strength=float(edge[right-4:right+5].max())
                if right_strength < 15:
                    continue
                extra = [p for p in peaks if xs[0]+8 < p < xs[-1]-8 and
                         min(abs(p-x) for x in xs) >= 8]
                score = sum(max(0, float(edge[x])-25) for x in xs) - 30*sum(missing) - 0.7*sum(
                    max(0, float(edge[p])-25) for p in extra)
                candidates.append((score, xs))
    if not candidates:
        return small_boxes
    candidates.sort(key=lambda c: c[0], reverse=True)
    xs = candidates[0][1]
    boxes=[(x+3, 261, 68, 116) for x in xs]
    if small_boxes and len(small_boxes) != len(boxes):
        if catalog is None or faces is None:
            return []
        match = matcher if matcher is not None else face_matcher(catalog, faces)
        def evidence(layout):
            return sum(bool(match(frame,box,
                (box[0]+3,277,layout[i+1][0]-5 if i+1<len(layout) else box[0]+66,357)))
                for i,box in enumerate(layout))
        return small_boxes if evidence(small_boxes)>evidence(boxes) else boxes
    return boxes

