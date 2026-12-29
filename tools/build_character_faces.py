"""Cache small character-face templates for opponent previews."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from fetch_card_art import fetch

root=Path(__file__).resolve().parents[1]
snapshot=root/'catalog/local-snapshot'
chars=json.loads((snapshot/'characters.json').read_text(encoding='utf8'))
folder=root/'work/character-art'
folder.mkdir(parents=True,exist_ok=True)
with ThreadPoolExecutor(max_workers=8) as pool:
    results=list(pool.map(lambda c:fetch(c['art'],folder),[c for c in chars if c.get('art')]))
faces={}
for c in chars:
    path=folder/(str(c.get('art'))+'.png')
    if path.exists():
        b=cv2.imread(str(path))
        if b is not None:
            faces[str(c['id'])]=cv2.resize(b,(96,168),interpolation=cv2.INTER_AREA)
np.savez_compressed(snapshot/'character_faces.npz',**faces)
print('Character templates:',len(faces),'failed:',sum(not ok for _,ok in results))
