"""Шаг 4.48: ценность неизвестного. Дверь, что ни разу не пустила, с каждым известным
предметом испробована, а за ней — неизведанное: опыт стоит ожидаемой информации о том,
есть ли правило, которого агент ещё не представил, I = h2(q·r) − q·h2(r)."""

import unittest

from asi.agents.causal import CausalAgent
from asi.agents.grid import KEY, RIDDLE2

DOOR = (5, 5)


def agent(unknown, tries, frontier=True):
    ag = CausalAgent(seed=0, unknown=unknown)
    ag.items = {KEY}
    ag.n[RIDDLE2] = tries
    ag.exhausted[RIDDLE2] = (len(ag.items), DOOR, frontier, 0)
    ag.now = 1000                                # дверь заброшена: не пробовал дольше stale
    return ag


def extra(ag):
    base = CausalAgent(seed=0)
    base.n[RIDDLE2], base.now = ag.n[RIDDLE2], ag.now
    return ag._cell_bits(RIDDLE2, frozenset()) - base._cell_bits(RIDDLE2, frozenset())


class TestUnknown(unittest.TestCase):
    def test_off(self):
        self.assertEqual(extra(agent(0.0, 1)), 0.0)

    def test_value_is_mutual_information(self):
        # q = ½·0.9 / (½·0.9 + ½) после одной неудачи; I = h2(q·r) − q·h2(r)
        self.assertAlmostEqual(extra(agent(0.1, 1)), 0.0530, places=3)

    def test_decays_with_failures(self):
        vals = [extra(agent(0.3, n)) for n in (1, 5, 20, 60)]
        self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])))
        self.assertLess(vals[-1], 1e-6)

    def test_only_when_neglected(self):
        """Пока дверь пробую и так, вопросы задают сами гипотезы."""
        ag = agent(0.3, 1)
        ag.now = ag.stale - 1
        self.assertEqual(extra(ag), 0.0)

    def test_needs_unknown_behind(self):
        self.assertEqual(extra(agent(0.3, 1, frontier=False)), 0.0)

    def test_common_cell_dropped(self):
        """Стена: в начале жизни видны 1–2 её клетки, потом — десятки. Это не дверь."""
        ag = agent(0.3, 1)
        ag.count[RIDDLE2] = 40
        ag.map = {(i, j): 0 for i in range(12) for j in range(12)}
        ag.act({"pos": (1, 1), "inventory": frozenset(), "view": {}, "energy": 50})
        self.assertNotIn(RIDDLE2, ag.exhausted)

    def test_rare_only_after_seeing_much(self):
        ag = agent(0.3, 1)
        ag.count[RIDDLE2] = 1
        ag.act({"pos": (1, 1), "inventory": frozenset(), "view": {}, "energy": 50})
        self.assertEqual(extra(ag), 0.0)                 # видел мало: ещё не знаю, редкость ли

    def test_new_item_reopens_hypotheses(self):
        """Появился новый предмет — сначала его спросят сами гипотезы."""
        ag = agent(0.3, 1)
        ag.items.add(KEY + 100)
        self.assertEqual(extra(ag), 0.0)


if __name__ == "__main__":
    unittest.main()
