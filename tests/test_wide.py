"""Шаг 6.5: язык выражений шире (коэффициент ±2), догадки из двух равенств, решатель счёта,
и проверка кирпичей-выражений на прошлом опыте разом (_try_arith)."""

import json
import unittest

from asi import general
from asi.agents.causal import CausalAgent
from asi.agents.envs import RIDDLE
from asi.agents.hypotheses import Passability
from asi.arena import live

CFG = json.loads(general.CONFIG.read_text())["config"]
XY, YZ = ("lin", ((11, 1), (17, -1))), ("lin", ((17, 1), (19, -1)))


class TestWide(unittest.TestCase):
    def test_exprs(self):
        """Второй уровень — после первого, у одной кнопки ±2; без wide — прежний список."""
        one = Passability._exprs([1, 2, 3])
        both = Passability._exprs([1, 2, 3], True)
        self.assertEqual(both[:len(one)], one)
        self.assertEqual(len(both) - len(one), 39)
        self.assertIn(("lin", ((1, 1), (2, -2))), both)
        self.assertEqual({Passability._level(e) for e in both[len(one):]}, {2})
        self.assertEqual({Passability._level(e) for e in one}, {1})

    def test_try_arith_same(self):
        """Разом — те же гипотезы до бита, что по одной (_try_part)."""
        seed = 6000
        rule = general.rules(seed, general.HELDOUT63)[1]
        a = CausalAgent(seed=seed, **dict(CFG, arith=7))
        live(a, general.world(seed, rule), 1200)
        pt = a.pass_[RIDDLE]
        pt = getattr(pt, "habit", pt)
        items = [b for b in pt._bricks() if pt._is_arith(b)]
        fast = pt._try_arith(items)
        self.assertGreater(len(fast), 100)
        for it, h in fast.items():
            slow = pt._try_part(it)
            self.assertEqual(h["loss"], slow["loss"])
            self.assertEqual(dict(h["counts"]), dict(slow["counts"]))

    def test_solve_one(self):
        """Одно равенство: меньше всего нажатий, все кнопки нажаты, last — последней."""
        now = {11: 5, 17: 1}
        seq = CausalAgent._aim_solve(((("lin", ((11, 1), (17, -2))), 0),), now, None)
        self.assertEqual(sorted(seq), [11, 17, 17])      # 6 − 2·3 = 0
        seq = CausalAgent._aim_solve(((XY, 0),), {11: 117, 17: 71}, 19)
        self.assertEqual(seq.count(17), 46)
        self.assertEqual(seq[-1], 19)
        self.assertIsNone(CausalAgent._aim_solve(((("lin", ((11, 1), (17, 1))), 0),), now, None))

    def test_solve_two(self):
        """Два равенства: «все три поровну» от 117, 71, 75 — догнать до 117."""
        seq = CausalAgent._aim_solve(((XY, 0), (YZ, 0)), {11: 117, 17: 71, 19: 75}, 11)
        self.assertEqual((seq.count(17), seq.count(19), seq.count(11)), (47, 43, 1))
        self.assertEqual(seq[-1], 11)

    def test_cost_order(self):
        """Цена: второе равенство и второй уровень дороже; далёкая догадка — дольше."""
        pt = Passability()
        self.assertLess(CausalAgent._aim_cost(pt, ((XY, 0),)), CausalAgent._aim_cost(pt, ((XY, 0), (YZ, 0))))
        self.assertLess(CausalAgent._aim_cost(pt, ((XY, 0),)), CausalAgent._aim_cost(pt, ((("lin", ((11, 1), (17, -2))), 0),)))
        self.assertGreater(CausalAgent._aim_far(((XY, 0),), {11: 50, 17: 1}), CausalAgent._aim_far(((XY, 0),), {11: 2, 17: 1}))

    def test_virgin_gate(self):
        """virgin — раньше только у двери, что не пустила ни разу."""
        a = CausalAgent(seed=1, **dict(CFG, virgin=100))
        a.n[RIDDLE] = 150
        self.assertTrue(a._aim_on(RIDDLE))
        a.passes[RIDDLE] = 1
        self.assertFalse(a._aim_on(RIDDLE))


if __name__ == "__main__":
    unittest.main()
