"""Шаг 4.27: граница окна «a позже b не больше k» — из опыта, а не из сетки."""

import unittest

from asi.agents.hypotheses import WINDOWS, Passability

A, B = 11, 17


def model(fit):
    pt = Passability(fit=fit)
    pt.marks = {A, B}
    # пускает, если B нажата не позже 10 шагов после A (10 нет в сетке окон)
    for i in range(60):
        gap = 1 + i % 16
        t = 100 * (i + 1)
        pt.hist.append((frozenset(), gap <= 10, {"t": t, "last": {A: t - gap - 1, B: t - 1}, "tries": i, "me": 5}))
    return pt


class TestFit(unittest.TestCase):
    def test_window_from_experience(self):
        pt = model(True)
        self.assertNotIn(10, WINDOWS)
        self.assertEqual(pt._fitted(sorted(pt.marks)), [])          # пара ещё не изобретена
        pt.invented = [("prog", ("dt", B, A), ("in", 8))]
        self.assertEqual(pt._fitted(sorted(pt.marks)), [("prog", ("dt", B, A), ("in", 10))])
        self.assertIn(("prog", ("dt", B, A), ("in", 10)), pt._bricks())

    def test_off_by_default(self):
        pt = model(False)
        pt.invented = [("prog", ("dt", B, A), ("in", 8))]
        self.assertNotIn(("prog", ("dt", B, A), ("in", 10)), pt._bricks())


if __name__ == "__main__":
    unittest.main()
