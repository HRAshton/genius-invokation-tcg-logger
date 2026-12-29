"""Cache character portrait icons for reading deck editor selections."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fetch_card_art import fetch

root=Path(__file__).resolve().parents[1]
snapshot=root/'catalog/local-snapshot'
chars=json.loads((snapshot/'characters.json').read_text(encoding='utf8'))
folder=root/'work/character-icons'
folder.mkdir(parents=True,exist_ok=True)
with ThreadPoolExecutor(max_workers=8) as pool:
    results=list(pool.map(lambda c:fetch(c['icon'],folder),[c for c in chars if c.get('icon')]))
icons={}
for c in chars:
    path=folder/(str(c.get('icon'))+'.png')
    if path.exists():
        b=cv2.imread(str(path))
        if b is not None:
            icons[str(c['id'])]=cv2.resize(b,(64,64),interpolation=cv2.INTER_AREA)
np.savez_compressed(snapshot/'character_icons.npz',**icons)
print('Portrait icons:',len(icons),'failed:',sum(not ok for _,ok in results))
