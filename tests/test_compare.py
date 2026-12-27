"""Шаг 4.56: парное сравнение и знаковый критерий (asi/compare.py)."""

import unittest

from asi import compare


class TestCompare(unittest.TestCase):
    def test_sign_test(self):
        self.assertEqual(compare.sign_test(0, 0), 1.0)
        self.assertEqual(compare.sign_test(3, 3), 1.0)
        self.assertAlmostEqual(compare.sign_test(10, 0), 2 / 1024)
        self.assertAlmostEqual(compare.sign_test(0, 10), 2 / 1024)
        self.assertGreater(compare.sign_test(13, 7), 0.2)       # 13 против 7 — ещё не знание

    def test_paired(self):
        base = {1: True, 2: False, 3: True, 4: False}
        new = {1: True, 2: True, 3: False, 4: True, 5: True}  # мир 5 — только у нового
        n, b, w, win, lose, p = compare.paired(base, new)
        self.assertEqual((n, b, w, win, lose), (4, 2, 3, 2, 1))
        self.assertEqual(p, 1.0)


if __name__ == "__main__":
    unittest.main()
