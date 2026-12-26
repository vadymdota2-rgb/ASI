"""Шаг 4.52: опыт как исключение гипотез (asi/agents/design.py)."""

import random
import unittest

from asi.agents import design as DS

X, Y, ME = 11, 17, 21


def ctx(t, last, counts=None):
    return {"t": t, "last": {**last, ME: 0}, "counts": counts or {}, "me": ME, "tries": 0}


class TestForm(unittest.TestCase):
    def test_kinds_and_windows_from_rite(self):
        rite = ("all", ((8, 1, 1), (("order", X), 1, 1), (("since", X, 16), 0, 12),
                        (("prog", ("dt", Y, X), ("in", 9)), 1, 1)))
        kinds, wins = DS.form([rite])
        self.assertEqual(set(kinds), {"order", "since", "gap"})   # предмет в руках — не вид опыта
        self.assertEqual(wins, (9, 12))

    def test_no_rites(self):
        self.assertEqual(DS.form([]), (DS.KINDS, DS.WINDOWS))


class TestSample(unittest.TestCase):
    def test_rules_over_marks(self):
        rules = DS.sample([X, Y], ("since", "after"), (5,), 16, random.Random(0), n=50)
        self.assertEqual(len(rules), 50)
        for r in rules:
            self.assertTrue(1 <= len(r) <= 3)
            for a, lo, hi in r:
                self.assertIn(a[0], ("since", "after"))
                if a[0] == "since":
                    self.assertEqual((lo, hi), (0, 5))


class TestScores(unittest.TestCase):
    RULE = ((("since", X, 16), 0, 5),)                # «X не старше 5 шагов»

    def test_recent_press_beats_repeat_of_failure(self):
        """Неудачи были, когда X нажат давно: серия, где X нажат только что, вероятнее
        откроет дверь, чем повтор неудачи."""
        fails = [ctx(100, {X: 80}), ctx(200, {X: 170})]
        old = [ctx(300, {X: 280})]
        fresh = [ctx(300, {X: 297})]
        sc = DS.scores([self.RULE, ((("order", Y), 1, 1),)], fails, [old, fresh])
        self.assertGreater(sc[1], sc[0])

    def test_failure_lowers_weight(self):
        fails = [ctx(100, {X: 98})]                   # кандидат был верен — и не пустило
        sc = DS.scores([self.RULE], fails, [[ctx(300, {X: 297})]])
        self.assertAlmostEqual(sc[0], 1.0)            # доля — от суммы весов
        sc2 = DS.scores([self.RULE, ((("order", Y), 1, 1),)], fails, [[ctx(300, {X: 297})]])
        self.assertLess(sc2[0], 0.5)                  # второй кандидат не задет неудачей

    def test_pass_where_false_lowers_weight(self):
        passes = [ctx(100, {X: 60, Y: 99})]           # пустило: X нажат давно, Y — после прохода
        cand = [[ctx(300, {X: 297})], [ctx(300, {Y: 299})]]
        sc = DS.scores([self.RULE, ((("order", Y), 1, 1),)], [], cand, passes=passes)
        self.assertGreater(sc[1], sc[0])

    def test_any_try_counts(self):
        """Серия — несколько попыток подряд: кандидат засчитан, если верен хоть в одной."""
        sc = DS.scores([self.RULE], [], [[ctx(300, {X: 290}), ctx(301, {X: 297})]])
        self.assertAlmostEqual(sc[0], 1.0)

    def test_cache(self):
        c = ctx(100, {X: 98})
        cache = {}
        a = DS.values([("since", X, 16)], [c], cache)
        b = DS.values([("since", X, 16)], [c], cache)
        self.assertEqual(a.tolist(), b.tolist())
        self.assertIn(id(c), cache)


if __name__ == "__main__":
    unittest.main()
