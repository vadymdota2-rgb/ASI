"""Шаг 4.28: где вырастает новое — агент учит из опыта, а не по догадке «давно не видел»."""

import unittest

from asi.agents.causal import CausalAgent
from asi.agents.revisit import RG_MIN, Revisit, rg_bin


class TestRegrow(unittest.TestCase):
    def test_guess_without_experience(self):
        """Без опыта — прежняя догадка: интерес растёт со временем до 1."""
        c = Revisit(100, regrow=True).curve(0)
        self.assertEqual(c, sorted(c))
        self.assertEqual(c[-1], 1.0)
        self.assertLess(c[rg_bin(10)], 0.2)

    def test_learns_where_food_appears(self):
        """Возвраты через 32–63 шага всегда пусты, через 64–127 — с едой: интерес следует опыту."""
        r, now = Revisit(200, regrow=True), 1000
        near, far = rg_bin(40), rg_bin(80)
        guess = r.curve(now)
        r.rg_n[near], r.rg_k[near] = 10 * RG_MIN, 0
        r.rg_n[far], r.rg_k[far] = 10 * RG_MIN, 5 * RG_MIN
        c = r.curve(now)
        self.assertLess(c[near], 0.1 * guess[near])
        self.assertGreater(c[far], 1.8 * guess[far])          # почти вдвое чаще среднего
        r.changed = now - 10                                  # мир только что удивил
        self.assertEqual(r.curve(now), guess)                 # — опыт о прошлом мире не в счёт

    def test_seen_for_planner(self):
        """План получает «когда видел», дающее выученный интерес по прежней формуле."""
        r, now = Revisit(100, regrow=True), 1000
        seen = {(1, 1): 999, (2, 2): 920}
        far = rg_bin(80)
        r.rg_n[far], r.rg_k[far] = 10 * RG_MIN, 5 * RG_MIN
        s = r.seen_for_plan(seen, now)
        self.assertEqual(s[(1, 1)], 999)                        # только что видел
        self.assertAlmostEqual(min(1.0, (now - s[(2, 2)]) / r.stale), r.curve(now)[far], places=2)
        self.assertIs(Revisit(100).seen_for_plan(seen, now), seen)   # выключено — как было

    def test_counts_only_new_things(self):
        """Новое — появившееся (еда, ключ), а не исчезнувшее и не только что виденное."""
        r = Revisit(100, regrow=True)
        r.look(50, 0, 2)                 # пол -> еда
        r.look(50, 2, 0)                 # еда съедена
        r.look(1, 0, 2)                  # перерыва не было
        self.assertEqual((sum(r.rg_n), sum(r.rg_k)), (2, 1))

    def test_agent_feeds_planner(self):
        """Агент с regrow живёт и считает возвраты."""
        from asi.agents.envs import ENVS
        from asi.arena import live
        a = CausalAgent(seed=1, regrow=True)
        live(a, ENVS["сад"][0](1), 300)
        self.assertGreater(sum(a.revisit.rg_n), 0)


if __name__ == "__main__":
    unittest.main()
