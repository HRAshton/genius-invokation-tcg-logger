"""Evaluate labelled binary glyph masks from disjoint recording episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from gil_replay.number_evaluation import evaluate_numbers


def load_dataset(manifest: Path):
    root = manifest.resolve().parent
    data = json.loads(manifest.read_text(encoding="utf8"))
    if data.get("schema") != "gil.number-masks.v1":
        raise ValueError("Unsupported number-mask dataset")
    hashes = {}

    def load_mask(name):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Mask must be inside the dataset directory")
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L"))
        if not np.isin(mask, (0, 255)).all():
            raise ValueError(f"Expected a binary foreground mask: {name}")
        return mask

    templates = {}
    training_episodes = set()
    for row in data["templates"]:
        digit = row["digit"]
        if type(digit) is not int or not 0 <= digit <= 9:
            raise ValueError("Invalid template digit")
        training_episodes.add(row["episode"])
        templates.setdefault(digit, []).append(load_mask(row["file"]))
    training_hashes = set(hashes.values())
    samples = []
    for row in data["samples"]:
        if row["episode"] in training_episodes:
            raise ValueError("Training and evaluation episodes must be disjoint")
        expected = row["expected"]
        if expected is not None and (type(expected) is not int or expected < 0):
            raise ValueError("Invalid expected number")
        mask = load_mask(row["file"])
        if hashes[row["file"]] in training_hashes:
            raise ValueError("Evaluation mask duplicates a training mask")
        samples.append((row["episode"], mask, expected))
    if len(templates) < 2 or not samples:
        raise ValueError("At least two digit classes and one sample are required")
    return templates, samples, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--min-score", type=float, required=True)
    parser.add_argument("--min-margin", type=float, required=True)
    args = parser.parse_args()
    templates, samples, hashes = load_dataset(args.manifest)
    report = evaluate_numbers(samples, templates, min_score=args.min_score,
                              min_margin=args.min_margin)
    print(json.dumps({"schema": "gil.number-evaluation.v1", "input_sha256": hashes,
                      "min_score": args.min_score, "min_margin": args.min_margin,
                      **report}, indent=2))


if __name__ == "__main__":
    main()
