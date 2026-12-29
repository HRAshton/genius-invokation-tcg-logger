"""Build HP glyph references from manually labeled 772×360 video frames."""
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "tests/fixtures/video_actions"
POINTS = {
    "4-before": [(282,50,6),(359,65,3),(437,50,8),(282,210,6),(359,225,6),(437,225,10)],
    "7-before": [(282,65,10),(359,50,10),(437,50,10),(282,225,10),(359,210,10),(437,225,10)],
    "3-before": [(359,65,5),(282,210,10),(359,225,8),(437,225,10)],
    "3-after": [(359,65,1)],
    "3-290": [(320,65,2),(399,50,6)],
    "4-kitty": [(282,210,4),(359,225,6),(437,225,10)],
    "2-after": [(282,50,7),(359,65,3),(437,50,10),(282,210,5),(359,225,8),(437,225,10)],
    "7-after": [(282,65,9)],
}


def main():
    tiles, labels, sources = [], [], []
    for name, points in POINTS.items():
        gray = cv2.imread(str(ROOT / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(name)
        for x, y, hp in points:
            tiles.append(gray[y-8:y+9, x-8:x+9])
            labels.append(hp)
            sources.append(f"{name}:{x},{y}")
    out = PROJECT / "src/gil_replay/assets/video_hp.npz"
    np.savez_compressed(out, tiles=np.stack(tiles), labels=np.array(labels),
                        sources=np.array(sources))


if __name__ == "__main__":
    main()
