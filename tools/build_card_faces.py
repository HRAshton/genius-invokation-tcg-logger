"""Build small recognition templates from cached card artwork."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / 'catalog/local-snapshot/card_art'
faces = {}
for path in sorted(folder.glob('*.png')):
    image = cv2.imread(str(path))
    if image is not None:
        faces[path.stem] = cv2.resize(image, (96, 168), interpolation=cv2.INTER_AREA)
np.savez_compressed(folder.parent / 'card_faces.npz', **faces)
print(f'Built {len(faces)} templates')
