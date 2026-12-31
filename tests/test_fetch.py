"""Шаг 4.78: сначала то, чего ещё не пробовал — предмет, которого агент ни разу не нёс,
или край знакомой карты, пока дверь ни разу не пустила."""
import json
import unittest

from asi import curriculum
from asi.agents.causal import CausalAgent
from asi.agents.grid import EMPTY, KEY3, RIDDLE, WALL
from asi.arena import live


class TestFetch(unittest.TestCase):
    def test_takes_untried_key(self):
        """Уровень 13, мир 216: правило требует зелёный ключ, а агент без fetch (поколение 49)
        его ни разу не берёт (1500 шагов); с fetch — берёт рано."""
        with open("asi/agents/improved.json") as f:
            cfg = json.load(f)["config"]

        def first(**k):
            env, _ = curriculum.world(216, 13)
            a, got = CausalAgent(seed=216, **dict(cfg, **k)), []
            live(a, env, 1500, lambda t, obs, x, nobs: got.append(t) if KEY3 in nobs["inventory"] else None)
            return got[0] if got else None
        self.assertIsNone(first(fetch=0))
        self.assertIsNotNone(first(fetch=10))
        self.assertLess(first(fetch=10), 600)

    def test_goal(self):
        """_fetch: неиспробованный предмет — ближе края карты; без него — край карты; дверь,
        которая уже пускала, или мало попыток — плана нет."""
        a = CausalAgent(seed=0, fetch=3)
        a.map = {(i, j): EMPTY for i in range(5) for j in range(5)}
        for i in range(5):
            a.map[(i, 5)] = WALL
        a.map[(2, 5)] = RIDDLE
        a.map[(4, 4)] = KEY3
        a.count[RIDDLE] = 1
        a.pass_[RIDDLE].timed = True
        a.n[RIDDLE] = 5
        near = {p: abs(p[0]) + abs(p[1]) for p in a.map if a.map[p] == EMPTY or a.map[p] == KEY3}
        got = a._fetch((0, 0), frozenset(), near, None)
        self.assertEqual(got["way"], [(4, 4)])
        a.items.add(KEY3)
        got = a._fetch((0, 0), frozenset(), near, None)
        self.assertEqual(got["way"], [(0, 0)])          # край карты: у (0, 0) соседи вне карты
        a.outcomes[RIDDLE].add(False)
        a.n[RIDDLE] = 2                                  # мало попыток — рано
        self.assertIsNone(a._fetch((0, 0), frozenset(), near, None))
        a.n[RIDDLE] = 5
        a.outcomes[RIDDLE].add(True)
        self.assertIsNone(a._fetch((0, 0), frozenset(), near, None))


if __name__ == "__main__":
    unittest.main()
