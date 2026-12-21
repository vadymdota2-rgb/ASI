"""Шаг 4.28: где вырастает новое — агент учит из опыта, а не по догадке «давно не видел»."""

import unittest

from asi.agents.causal import RG_MIN, CausalAgent, _rg_bin


class TestRegrow(unittest.TestCase):
    def test_guess_without_experience(self):
        """Без опыта — прежняя догадка: интерес растёт со временем до 1."""
        a = CausalAgent(seed=1, stale=100, regrow=True)
        c = a._stale_curve()
        self.assertEqual(c, sorted(c))
        self.assertEqual(c[-1], 1.0)
        self.assertLess(c[_rg_bin(10)], 0.2)

    def test_learns_where_food_appears(self):
        """Возвраты через 32–63 шага всегда пусты, через 64–127 — с едой: интерес следует опыту."""
        a = CausalAgent(seed=1, stale=200, regrow=True)
        a.now = 1000
        near, far = _rg_bin(40), _rg_bin(80)
        guess = a._stale_curve()
        a.rg_n[near], a.rg_k[near] = 10 * RG_MIN, 0
        a.rg_n[far], a.rg_k[far] = 10 * RG_MIN, 5 * RG_MIN
        c = a._stale_curve()
        self.assertLess(c[near], 0.1 * guess[near])
        self.assertGreater(c[far], 1.8 * guess[far])          # почти вдвое чаще среднего
        a.changed = a.now - 10                                # мир только что удивил
        self.assertEqual(a._stale_curve(), guess)             # — опыт о прошлом мире не в счёт

    def test_seen_for_planner(self):
        """План получает «когда видел», дающее выученный интерес по прежней формуле."""
        a = CausalAgent(seed=1, stale=100, regrow=True)
        a.now = 1000
        a.seen = {(1, 1): 999, (2, 2): 920}
        far = _rg_bin(80)
        a.rg_n[far], a.rg_k[far] = 10 * RG_MIN, 5 * RG_MIN
        s = a._stale_seen()
        self.assertEqual(s[(1, 1)], 999)                        # только что видел
        want = a._stale_curve()[far]
        self.assertAlmostEqual(min(1.0, (a.now - s[(2, 2)]) / a.stale), want, places=2)


if __name__ == "__main__":
    unittest.main()
