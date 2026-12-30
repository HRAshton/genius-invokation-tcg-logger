"""Read phone support and summon slots. Call only on a verified battle board.

Artwork and badge digits are independent RGB samples. No temporal carry-over.
"""
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .field_objects import agreed
from .phone_widgets import correlation, valid

ART = {'support': ('timmie', 'golden_house', 'zhang'), 'summon': ('isotoma', 'pearl')}
COUNTERS = {'timmie': 'support', 'golden_house': 'house', 'isotoma': 'summon', 'pearl': 'summon'}
LIMIT = {'timmie': 2, 'golden_house': 2, 'isotoma': 3, 'pearl': 2}


@lru_cache(maxsize=1)
def references():
    with np.load(Path(__file__).parent / 'assets' / 'field-objects.npz', allow_pickle=False) as data:
        return dict(data)


def _badge(frame, x, y, key):
    tile = frame[y-3:y+11, x+40:x+52]
    prefix = COUNTERS[key]
    refs = references()
    scores = sorted(((correlation(tile, ref), int(k[-1])) for k, ref in refs.items()
                     if k.startswith(prefix) and k[-1].isdigit()), reverse=True)
    score, n = scores[0]
    if (score >= .89 and score - scores[1][0] >= .14 and n <= LIMIT[key]
            and np.abs(tile.astype(float) - refs[prefix+str(n)]).mean() < 23):
        return n
    return None


def _bare(tile):
    # Only the teal board is negative evidence. A dim panel is not empty.
    r,g,b = tile.astype(np.int16).transpose(2,0,1)
    return ((g > 77) & (g < 176) & (g-r > 13) & (g-r < 47) & (abs(g-b) < 13)).mean() > .91


def read_slots(frame):
    if not valid(frame):
        return {}
    refs = references()
    result: dict[tuple[str, str, int], tuple[str | None, int | None]] = {}
    for side, top in (('opponent',33), ('ours',201)):
        for kind, left in (('support',125), ('summon',539)):
            for slot in range(4):
                x, y = left + (slot % 2)*61, top + (slot // 2)*65
                tile = frame[y+6:y+53, x+3:x+40]
                pos = (side, kind, slot+1)
                # The bottom skill buttons overlap unused fourth-row space.
                if _bare(tile[4:17] if y == 266 else tile):
                    result[pos] = ('empty', None)
                    continue
                scores = []
                for k in ART[kind]:
                    variations = [k, k+'_alt'] if k+'_alt' in refs else [k]
                    best = max(variations, key=lambda v: correlation(tile, refs[v]))
                    scores.append((correlation(tile, refs[best]), k, best))
                scores.sort(reverse=True)
                score,key,example = scores[0]
                if (score < .84 or score - scores[1][0] < .16
                        or np.abs(tile.astype(float)-refs[example]).mean() > 25):
                    result[pos] = (None, None)
                    continue
                result[pos] = (key, _badge(frame,x,y,key) if key in COUNTERS else None)
    return result


def combine(samples):
    """Never vote away a readable contradiction, even by a majority."""
    minimum = 1 if len(samples)==1 else 2
    result: dict[str, Any] = {'ours': [], 'opponent': []}
    unknown = []
    if not samples or not all(samples):
        return None
    for pos in samples[0]:
        side, kind, slot = pos
        candidates = [s.get(pos,(None,None)) for s in samples]
        key = agreed([k for k,_ in candidates], minimum)
        if key == 'empty':
            continue
        if key is None:
            unknown.append(f'{side}.{kind}.{slot}')
            continue
        item = dict(key=key, kind=kind, slot=slot)
        if key in COUNTERS:
            item['counter'] = agreed([v for k,v in candidates if k == key], minimum)
        result[side].append(item)
    if unknown:
        result['unknown'] = unknown
    return result


def observe_objects(*frames):
    return combine([read_slots(f) for f in frames])


def as_rows(objects):
    if not objects:
        return []
    return [dict(side=side, **item) for side in ('ours','opponent') for item in objects[side]]


def attach(table, objects):
    """Propagate a single observation to the public and detailed GIL schemas."""
    table['field_objects'] = objects or {'ours': None, 'opponent': None}
    uncertain = (not objects or objects.get('unknown') or
                 any(item.get('counter', 0) is None for item in as_rows(objects)))
    unresolved = [k for k in table['unresolved'] if k != 'field_objects']
    table['unresolved'] = unresolved + (['field_objects'] if uncertain else [])
    field = table.get('field_observation')
    if field is not None:
        field['field_objects'] = as_rows(objects)
        if uncertain:
            field['unknown']['field_objects'] = 'inspection_required'
        else:
            field['unknown'].pop('field_objects', None)
        field['inspection_requests'] = [{'slot': name} for name in (objects or {}).get('unknown',[])]
        field['inspection_requests'] += [dict(side=o['side'],kind=o['kind'],slot=o['slot'],
                                              reason='counter_unverified')
                                         for o in as_rows(objects) if o.get('counter',0) is None]
    return table


@lru_cache(maxsize=1)
def _catalog_support_references():
    """Small central crops of ordinary catalog artwork, not per-card templates.

    The phone support tile is a center crop of the tall card face. Include
    non-support artwork as negative evidence and keep shared art ambiguous.
    """
    import cv2

    from .local_catalog import action_rows, rgb_templates
    by_art: dict[Any, list[dict[str, Any]]] = {}
    for row in action_rows().values():
        by_art.setdefault(row['art'], []).append(row)
    refs, identities = [], []
    for art, image in rgb_templates('cards').items():
        if art not in by_art:
            continue
        rows = by_art[art]
        identities.append(rows[0]['id'] if len(rows) == 1 and
                          rows[0]['type'] == 'GCG_CARD_ASSIST' else None)
        refs.append(np.stack([
            cv2.resize(image, (46, 80), interpolation=cv2.INTER_AREA)[18:65, 2:39],
            cv2.resize(image, (47, 81), interpolation=cv2.INTER_AREA)[18:65, 3:40],
        ]))
    return np.asarray(refs, dtype=np.int16), identities


def _block_sums(values):
    values = np.add.reduceat(values, np.arange(0, 47, 8), axis=-3, dtype=np.int32)
    return np.add.reduceat(values, np.arange(0, 37, 8), axis=-2, dtype=np.int32)


@lru_cache(maxsize=1)
def _support_block_sums():
    return _block_sums(_catalog_support_references()[0])


def _support_identity(tile):
    refs, identities = _catalog_support_references()
    if len(refs) < 2:
        return None
    # Block sums give a lower bound on pixel L1 distance. Restrict the full
    # comparison to candidates that could pass the distance and margin gates.
    lower = np.abs(_support_block_sums() - _block_sums(tile)).sum(axis=(2, 3, 4))
    lower = lower.min(axis=1) / (47 * 37 * 3 * 255)
    candidates = np.flatnonzero(lower <= .125)
    if not len(candidates) or lower[candidates].min() > .10:
        return None
    errors = np.abs(refs[candidates] - tile).mean(axis=(2, 3, 4)) / 255
    distances = errors.min(axis=1)
    order = np.argsort(distances)
    best = int(order[0])
    second_distance = float(distances[order[1]]) if len(order) > 1 else float("inf")
    variant = int(errors[best].argmin())
    if (distances[best] > .10 or second_distance - distances[best] < .025 or
            correlation(tile, refs[candidates[best], variant].astype(np.uint8)) < .84):
        return None
    return identities[candidates[best]]


def read_support_slots(frame):
    """Read all support slots as card IDs, 'empty', or None (unknown).

    Only call on a verified, unobscured battle board. The full artwork area
    must look like bare board to establish emptiness; never infer it from a
    missing identity. Keep the specialized counter reader independent.
    """
    if not valid(frame):
        return None
    result = {}
    for side, top in (('ours', 201), ('opponent', 33)):
        slots = []
        for slot in range(4):
            x, y = 125 + (slot % 2) * 61, top + (slot // 2) * 65
            tile = frame[y+6:y+53, x+3:x+40]
            slots.append('empty' if _bare(tile) else _support_identity(tile))
        result[side] = slots
    return result


def observe_support_slots(first, second):
    """Require two agreeing observations for every identity or empty slot."""
    a, b = read_support_slots(first), read_support_slots(second)
    if a is None or b is None:
        return None
    return {side: [x if x == y else None for x, y in zip(a[side], b[side], strict=False)]
            for side in ('ours', 'opponent')}
