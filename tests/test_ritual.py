"""Ритуал (шаг 4.38): от частного к общему. После прохода — самое узкое «И», верное при
нём; каждый новый проход его обобщает; то, что лишь «ничего не нажимал», в него не входит."""

import unittest

from asi.agents.grid import BUTTON, BUTTON2, BUTTON3, KEY
from asi.agents.hypotheses import Passability

ME = 20


def door(bounds=0):
    p = Passability(periods=16, events=True, compose=True, grammar=True, ritual=True, bounds=bounds)
    p.timed = True
    p.marks.update({BUTTON, BUTTON2, BUTTON3})
    return p


def ctx(t, last, counts):
    return {"t": t, "last": {**last, ME: 0}, "tries": 0, "me": ME, "counts": counts}


class TestRitual(unittest.TestCase):
    def test_specific_then_general(self):
        p = door()
        # проход: несу ключ, кнопка 3 шага назад (нажата дважды), вторая — 9 шагов назад
        p.learn(frozenset({KEY}), True, ctx(100, {BUTTON: 97, BUTTON2: 91}, {BUTTON: 2, BUTTON2: 1}))
        parts = {a: (lo, hi) for a, lo, hi in p.rite[1]}
        self.assertEqual(parts[KEY], (1, 1))
        self.assertEqual(parts[("since", BUTTON, 16)], (0, 3))
        self.assertEqual(parts[("count", BUTTON, 3)], (2, 3))
        self.assertEqual(parts[("after", BUTTON, BUTTON2)], (1, 1))
        self.assertEqual(parts[("prog", ("dt", BUTTON, BUTTON2), ("in", 6))], (1, 1))
        self.assertEqual(parts[("prog", ("n", BUTTON2), ("mod", 2))], (1, 1))   # нечётно
        # «ничего не нажимал» — не условие: третья кнопка не нажималась, и ни «НЕ … после
        # третьей», ни счёта, ни шагов после неё в ритуале нет («кнопка после третьей» —
        # есть: верно, пока третью не нажмёшь после кнопки)
        self.assertFalse([a for a, (lo, hi) in parts.items() if isinstance(a, tuple)
                          and BUTTON3 in a[1:] and (a[0] != "after" or not lo)])
        self.assertEqual(parts[("after", BUTTON, BUTTON3)], (1, 1))
        self.assertIn(p.rite, p.hyps)
        # второй проход без ключа, кнопка 7 шагов назад: ключ уходит, граница шире
        p.learn(frozenset(), True, ctx(200, {BUTTON: 193, BUTTON2: 190}, {BUTTON: 2, BUTTON2: 2}))
        parts = {a: (lo, hi) for a, lo, hi in p.rite[1]}
        self.assertNotIn(KEY, parts)
        self.assertEqual(parts[("since", BUTTON, 16)], (0, 7))
        self.assertNotIn(("prog", ("n", BUTTON2), ("mod", 2)), parts)          # то нечётно, то нет
        self.assertEqual(sum(1 for n in p.hyps if isinstance(n, tuple) and n[0] == "all"), 1)

    def test_rite_holds_at_every_pass(self):
        p = door()
        seen = [(frozenset({KEY}), ctx(50 * i + 30, {BUTTON: 50 * i + 25, BUTTON3: 50 * i + 20}, {BUTTON: 1}))
                for i in range(1, 6)]
        for inv, c in seen:
            p.learn(inv, False, dict(c, t=c["t"] - 10))
            p.learn(inv, True, c)
        for inv, c in seen:
            self.assertTrue(p._cond(p.rite, inv, c))
        self.assertEqual(p.best_rule(), min((n for n in p.hyps if n != p.rite), key=lambda n: p.hyps[n]["loss"]))

    def test_missing_phase(self):
        """Дверь пускает при t mod 10 < 5: отказы внутри ритуала (всё как при проходе, а
        не пустила) — ритуал получает фазу, и отрезок шире проходов (до отказов)."""
        p = door(bounds=1)
        for i in range(12):
            t = 10 * i + (2 if i % 2 == 0 else 7)
            p.learn(frozenset({KEY}), t % 10 < 5, ctx(t, {BUTTON: t - 3}, {BUTTON: 1}))
        parts = {a: (lo, hi) for a, lo, hi in p.rite[1]}
        phases = {a: v for a, v in parts.items() if isinstance(a, tuple) and a[0] == "t"}
        self.assertEqual(len(phases), 1)
        (a, (lo, hi)), = phases.items()
        for inv, moved, c in p.hist:              # ритуал с фазой отделяет все отказы
            self.assertEqual(p._cond(p.rite, inv, c), moved)
        self.assertLessEqual(lo, 2)

    def test_general_bound(self):
        """Широкая граница: из условий ритуала — те, без которых не объяснить отказы."""
        p = door(bounds=2)
        p.learn(frozenset({KEY}), True, ctx(100, {BUTTON: 97, BUTTON2: 95}, {BUTTON: 1, BUTTON2: 1}))
        # отказы: без ключа (всё прочее как при проходе) — ключ нужен
        for t in (130, 160, 190):
            p.learn(frozenset(), False, ctx(t, {BUTTON: t - 3, BUTTON2: t - 5}, {BUTTON: 1, BUTTON2: 1}))
        g = {a for a, _, _ in p.rite_gs[0][1]}
        self.assertEqual(g, {KEY})
        self.assertIn(p.rite_gs[0], p.hyps)
        self.assertTrue(g < {a for a, _, _ in p.rite[1]})

    def test_widen_general(self):
        """Ритуал знает только «кнопка не дальше 3 шагов» (так было при проходе). Отказы —
        когда кнопку не нажимал давно: широкая граница с bounds = 3 расширяет число до
        самого общего, что ещё отделяет отказы, — «не дальше 15»."""
        p = door(bounds=3)
        p.learn(frozenset({KEY}), True, ctx(100, {BUTTON: 97}, {BUTTON: 1}))
        for t in (140, 180, 220):
            p.learn(frozenset({KEY}), False, ctx(t, {BUTTON: t - 40}, {BUTTON: 1}))
        since = ("since", BUTTON, 16)
        self.assertIn((since, 0, 3), p.rite[1])
        lits = [x for g in p.rite_gs for x in g[1] if x[0] == since]
        self.assertTrue(lits)
        self.assertTrue(all(hi == 15 for _, _, hi in lits))
        for g in p.rite_gs:                       # каждая версия отделяет все отказы
            self.assertIn(g, p.hyps)
            for inv, moved, c in p.hist:
                self.assertEqual(p._cond(g, inv, c), moved)
        # при равных потерях первой идёт граница (короче), а не ритуал
        order = list(p.hyps)
        self.assertLess(order.index(p.rite_gs[0]), order.index(p.rite))

    def test_off_by_default(self):
        p = Passability(periods=16, events=True, compose=True, grammar=True)
        p.timed = True
        p.learn(frozenset({KEY}), True, ctx(100, {BUTTON: 97}, {BUTTON: 1}))
        self.assertIsNone(p.rite)


if __name__ == "__main__":
    unittest.main()


class TestWiden(unittest.TestCase):
    """Ревизия после 4.54: _widen перебирает лишь отказы, которые объясняет только
    расширяемое условие. Сверка с прежним перебором всех отказов на случайных данных."""

    @staticmethod
    def reference(p, g, fails, order):
        def bad(lit, j):
            a, lo, hi = lit
            v = p._cond(a, *fails[j])
            return isinstance(v, str) or not lo <= v <= hi

        def ok(lits):
            return all(any(bad(lit, j) for lit in lits) for j in range(len(fails)))

        rank = {lit: order[k] for k, lit in enumerate(g)}
        for lit in sorted(g, key=lambda x: -rank[x]):
            i = g.index(lit)
            rest = g[:i] + g[i + 1:]
            if ok(rest):
                g = rest
                continue
            for wider in p._wider(lit):
                if not ok(rest[:i] + [wider] + rest[i:]):
                    break
                g = rest[:i] + [wider] + rest[i:]
        return g

    def test_same_as_full_check(self):
        import random
        rng = random.Random(7)
        p = door(bounds=3)
        marks = [BUTTON, BUTTON2, BUTTON3]
        for _ in range(300):
            def one():
                t = rng.randrange(100, 400)
                last = {x: t - rng.randrange(1, 30) for x in marks if rng.random() < 0.8}
                inv = frozenset({KEY}) if rng.random() < 0.5 else frozenset()
                return inv, ctx(t, last, {x: rng.randrange(0, 4) for x in marks})
            fails = [one() for _ in range(rng.randrange(1, 12))]
            pool = [(KEY, 1, 1), (("since", BUTTON, 16), 0, rng.randrange(2, 9)),
                    (("count", BUTTON2, 3), rng.randrange(1, 4), 3), (("t", 10), 0, rng.randrange(2, 6)),
                    (("prog", ("dt", BUTTON, BUTTON2), ("in", rng.randrange(3, 12))), 1, 1),
                    (("after", BUTTON3, BUTTON), 1, 1)]
            g = rng.sample(pool, rng.randrange(1, len(pool) + 1))
            order = rng.sample(range(len(g)), len(g))
            self.assertEqual(p._widen(list(g), fails, order), self.reference(p, list(g), fails, order))


class TestWays(unittest.TestCase):
    """Пути «ИЛИ» (шаг 4.67): дверь пускает, если кнопка нажата только что ИЛИ вторая
    кнопка нажата дважды. У проходов разными путями общего нет — ритуал из всех проходов
    пуст, отказы внутри него; модель делит проходы на два пути."""

    def test_two_ways(self):
        p = Passability(periods=16, events=True, compose=True, grammar=True, ritual=True, bounds=2, ways=True)
        p.timed = True
        p.marks.update({BUTTON, BUTTON2, BUTTON3})
        seen = []
        for i in range(8):
            t = 100 * (i + 1)
            seen.append((ctx(t, {BUTTON: t - 2}, {BUTTON: 1}), True))                 # путь 1
            seen.append((ctx(t + 30, {BUTTON2: t + 22}, {BUTTON2: 2}), True))         # путь 2
            seen.append((ctx(t + 50, {BUTTON2: t + 45}, {BUTTON2: 1}), False))        # один раз — мало
            seen.append((ctx(t + 70, {BUTTON3: t + 66}, {BUTTON3: 1}), False))        # не та кнопка
        for c, moved in seen:
            p.learn(frozenset(), moved, c)
        self.assertIsNotNone(p.way)
        self.assertEqual(p.way[0], "any")
        self.assertIn(p.way, p.hyps)
        for c, moved in seen:                     # пути отделяют все отказы от всех проходов
            self.assertEqual(p._cond(p.way, frozenset(), c), moved)
        self.assertIn("ИЛИ", p.name_text(p.way, {BUTTON: "a", BUTTON2: "b", BUTTON3: "c"}))

    def test_off_by_default(self):
        p = door(bounds=2)
        for i in range(6):
            t = 100 * (i + 1)
            p.learn(frozenset(), True, ctx(t, {BUTTON: t - 2}, {BUTTON: 1}))
            p.learn(frozenset(), True, ctx(t + 30, {BUTTON2: t + 22}, {BUTTON2: 2}))
            p.learn(frozenset(), False, ctx(t + 50, {BUTTON2: t + 45}, {BUTTON2: 1}))
        self.assertIsNone(p.way)
