"""Build references for visible elemental icons from reviewed video frames."""
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "tests/fixtures/video_actions"
POINTS = {
    "pyro": ("3-before", 307, 190),
    "dendro": ("3-after", 386, 45),
    "cryo": ("2-after", 307, 190),
    "hydro": ("2-after", 386, 205),
    "electro": ("7-after", 307, 45),
}

if __name__ == "__main__":
    icons = {}
    for label, (name, x, y) in POINTS.items():
        image = cv2.imread(str(ROOT / f"{name}.png"))
        icons[label] = cv2.cvtColor(image[y-8:y+9, x-8:x+9], cv2.COLOR_BGR2RGB)
    np.savez_compressed(PROJECT / "src/gil_replay/assets/video_auras.npz", **icons)
