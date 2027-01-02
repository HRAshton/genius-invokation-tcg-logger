import unittest

import cv2
import numpy as np

from gil_replay.digit_reader import read_masked_number


def glyph(digit):
    tile = np.zeros((32, 24), np.uint8)
    cv2.putText(tile, str(digit), (2, 26), cv2.FONT_HERSHEY_SIMPLEX, .9, 255, 2)
    return tile


def number(digits, gap=3):
    pieces = []
    for digit in digits:
        tile = glyph(digit)
        _, xs = np.nonzero(tile)
        pieces.append(tile[:, xs.min():xs.max()+1])
    result = np.zeros((36, sum(p.shape[1] for p in pieces) + gap*(len(pieces)-1) + 8), np.uint8)
    x = 4
    for piece in pieces:
        result[2:34, x:x+piece.shape[1]] = piece
        x += piece.shape[1]+gap
    return result


class MaskedNumberTests(unittest.TestCase):
    def setUp(self):
        self.templates = {n: [glyph(n)] for n in range(10)}

    def test_variable_width_unseen_and_repeated_digits(self):
        for digits in ((1,), (1, 1, 7), (8, 0, 9), (4, 2)):
            with self.subTest(digits=digits):
                reading = read_masked_number(number(digits), self.templates,
                                             min_score=.7, min_margin=.04)
                self.assertEqual(reading.value, int("".join(map(str, digits))), reading)

    def test_empty_clipped_and_ambiguous_abstain(self):
        self.assertEqual(read_masked_number(np.zeros((10, 10), np.uint8), self.templates,
                                            min_score=.7, min_margin=.04).reason, "empty")
        clipped = number((3,))[:, 4:]
        self.assertEqual(read_masked_number(clipped, self.templates,
                                            min_score=.7, min_margin=.04).reason, "possibly_clipped")
        ambiguous = {1: [glyph(1)], 2: [glyph(1)]}
        self.assertIsNone(read_masked_number(number((1,)), ambiguous,
                                             min_score=.7, min_margin=.04).value)

    def test_adjacent_glyphs(self):
        reading = read_masked_number(number((8, 0, 9), gap=0), self.templates,
                                     min_score=.7, min_margin=.04)
        self.assertEqual(reading.value, 809)
