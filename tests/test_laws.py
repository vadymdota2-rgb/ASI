"""Шаг 6.9: библиотека законов из прошлых жизней — форма, цена описания, что записывается."""

import json
import math
import unittest

from asi import general
from asi.agents import laws as LW
from asi.agents.causal import AIM_VALUES, CausalAgent
from asi.agents.hypotheses import Passability
from asi.arena import live

CFG = json.loads(general.CONFIG.read_text())["config"]
X, Y, Z = 11, 17, 19


def lin(*terms):
    return ("lin", tuple(terms))


class TestLaws(unittest.TestCase):
    def test_form(self):
        """Форма — без кнопок и знака: «X − Y = 4» = «Z − X = 4» = «Y − X = −4»."""
        f = LW.form(lin((X, 1), (Y, -1)), 4)
        self.assertEqual(f, LW.form(lin((Z, 1), (X, -1)), 4))
        self.assertEqual(f, LW.form(lin((Y, 1), (X, -1)), -4))
        self.assertNotEqual(f, LW.form(lin((X, 2), (Y, -1)), 4))
        pair = ((lin((X, 1), (Y, -1)), 0), (lin((Z, 1), (X, -1)), 3))
        self.assertEqual(LW.law(pair), LW.law(pair[::-1]))

    def test_prior_kernel(self):
        """Соседнее значение вероятнее далёкого; другая форма — ноль; пустая — ноль."""
        lib = LW.LawLibrary()
        for v in (3, 4, 4):
            lib.record([LW.law(((lin((X, 1), (Y, -1)), v),))])
        lib.record([])
        p = [lib.prior(((lin((X, 1), (Z, -1)), v),)) for v in (5, 6, 9)]
        self.assertGreater(p[0], p[1])
        self.assertGreater(p[1], p[2])
        self.assertEqual(lib.prior(((lin((X, 2), (Z, -1)), 5),)), 0.0)
        self.assertEqual(LW.LawLibrary().prior(((lin((X, 1), (Z, -1)), 5),)), 0.0)
        self.assertIn(5, lib.values([1, -1]))
        self.assertIn(-5, lib.values([1, -1]))
        self.assertEqual(LW.LawLibrary.from_json(lib.to_json()).laws, lib.laws)

    def test_cost(self):
        """Цена с библиотекой: знакомая форма дешевле прежней, незнакомая — та же; без
        библиотеки (laws = 0) — прежняя число в число, и значения — только AIM_VALUES."""
        pt = Passability(arith=7)
        a = CausalAgent(seed=1, **dict(CFG, laws=0.0))
        g = ((lin((X, 1), (Y, -1)), 5),)
        self.assertEqual(a._gcost(pt, g), a._aim_cost(pt, g))
        self.assertEqual(a._aim_values(g[0][0], None), AIM_VALUES)
        lib = LW.LawLibrary()
        for _ in range(8):
            lib.record([LW.law(((lin((X, 1), (Y, -1)), 4),))])
        a.library, a.laws = lib, 1.0
        self.assertLess(a._gcost(pt, g), a._aim_cost(pt, g) - 1.0)
        h = ((lin((X, 2), (Y, -1)), 5),)
        self.assertEqual(a._gcost(pt, h), a._aim_cost(pt, h))
        self.assertIn(5, a._aim_values(g[0][0], lib))
        self.assertTrue(math.isfinite(a._gcost(pt, ((lin((X, 1), (Y, -1)), 300),))))
        a.lib_on = False                          # догадки из прохода — без библиотеки
        self.assertEqual(a._gcost(pt, g), a._aim_cost(pt, g))
        own = CausalAgent(seed=1, **dict(CFG, laws=1.0), library=lib)   # своя (жизнь агента)
        self.assertIs(own.library, lib)

    def test_off_same(self):
        """laws = 0 — жизнь та же действие в действие (библиотека не загружается)."""
        seed = 9483
        rule = general.rules(seed, general.HELDOUT67)[1]
        acts = []
        for cfg in (dict(CFG, laws=0.0), CFG):
            a, out = CausalAgent(seed=seed, **cfg), []
            live(a, general.world(seed, rule), 1200, lambda t, o, x, n: out.append(x))
            acts.append(out)
        self.assertEqual(acts[0], acts[1])
        self.assertIsNone(CausalAgent(seed=1, **dict(CFG, laws=0.0)).library)

    def test_found(self):
        """Записывается только понятое самим агентом: точное равенство в ритуале двери,
        которая по нему пускает."""
        a = CausalAgent(seed=1, **CFG)
        pt = Passability(arith=7)
        e = lin((X, 1), (Y, -1))
        pt.rite = ("all", ((("order", X), 1, 1), (("prog", e, ("val",)), 4, 4), (("prog", lin((X, 1), (Z, -1)), ("val",)), 2, 10**6)))
        pt.hist = [(frozenset(), True, None)] * LW.RECENT
        a.pass_ = {99: pt}
        a.passes[99] = LW.PASSED
        self.assertEqual(LW.found(a), [LW.law(((e, 4),))])
        pt.hist = [(frozenset(), False, None)] * LW.RECENT       # не пускает — не понял
        self.assertEqual(LW.found(a), [])


if __name__ == "__main__":
    unittest.main()
