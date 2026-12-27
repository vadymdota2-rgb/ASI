"""Шаг 4.56: парное сравнение и знаковый критерий (asi/compare.py); шаг 4.58: дверь по фазам (asi/phases.py)."""

import unittest

from asi import compare, phases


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

    def test_paired_know(self):
        base = {1: (True, 0.6, 0.7), 2: (False, 0.5, 0.5), 3: (True, 0.9, 0.9)}
        new = {1: (True, 0.6, 0.8), 2: (True, 0.7, 0.6), 3: (True, 0.9, 0.8)}
        kb, kw, win, lose, p = compare.paired_know(base, new, 1)
        self.assertAlmostEqual(kb, 0.7)
        self.assertAlmostEqual(kw, 2.2 / 3)
        self.assertEqual((win, lose), (2, 1))
        self.assertEqual(compare.paired_know(base, new, 0)[2:4], (1, 0))   # равные — не в счёт


class TestPhases(unittest.TestCase):
    def test_oracle_reset(self):
        """Оракул сбрасывает знание о двери в шаге 1500: перемена записана там; счёт фаз согласован."""
        import json
        cfg = json.loads(compare.CONFIG.read_text())["config"]
        got, stat, changes = phases.door_phases(cfg, 16, 212, reset=1500)
        self.assertIn(1500, changes)
        self.assertEqual(len(stat), len(phases.PHASES))
        for tries, right, passes, wrong in stat:
            self.assertLessEqual(right, tries)
            self.assertLessEqual(passes, tries)
            self.assertLessEqual(wrong, tries - right)
        self.assertGreater(stat[0][0], 0)                 # до смены агент пробовал дверь
        self.assertIsInstance(got, bool)


if __name__ == "__main__":
    unittest.main()
