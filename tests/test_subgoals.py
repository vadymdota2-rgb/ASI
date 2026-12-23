"""План через подцели (шаг 4.41, asi/agents/subgoals.py): ритуал по частям — кнопки
по порядку, потом дверь; судит модель двери; идёт по кратчайшим путям в обход чужого."""

import unittest
from collections import Counter
from types import SimpleNamespace

from asi.agents import subgoals as SG
from asi.agents.grid import BUTTON, BUTTON2, EMPTY, KEY, WALL
from asi.agents.hypotheses import Passability

DOOR = 20


def room():
    """Два ряда: я (1,1), ключ (1,2), кнопка (1,4), дверь (1,6); вторая кнопка (2,5).
    Ключ лежит на пути — его обходят по нижнему ряду."""
    mp = {}
    for i in range(4):
        for j in range(8):
            mp[(i, j)] = WALL if i in (0, 3) or j in (0, 7) else EMPTY
    mp[(1, 4)], mp[(2, 5)], mp[(1, 6)], mp[(1, 2)] = BUTTON, BUTTON2, DOOR, KEY
    return mp


def door_model():
    p = Passability(periods=16, events=True, compose=True, grammar=True, ritual=True)
    p.timed = True
    p.marks.update({BUTTON, BUTTON2})
    # проход: вторая кнопка 5 шагов назад, потом кнопка — 2 шага назад
    p.learn(frozenset(), True, {"t": 100, "last": {BUTTON: 98, BUTTON2: 95, DOOR: 0},
                                "tries": 0, "me": DOOR, "counts": {BUTTON: 1, BUTTON2: 1}})
    return p


class TestSubgoals(unittest.TestCase):
    def test_bfs_goes_round(self):
        mp = room()
        d = SG.bfs(mp, (1, 1))
        self.assertNotIn((1, 2), d)               # ключ не трогаю
        self.assertEqual(d[(1, 3)], 4)            # в обход: вниз, вправо ×2, вверх
        self.assertIsNone(SG.first_step(mp, (1, 1), (1, 1)))

    def test_plan_orders_buttons(self):
        mp = room()
        pt = door_model()
        agent = SimpleNamespace(map=mp, since={DOOR: Counter()}, grammar=True, now=200,
                                last_on={DOOR: 0}, n=Counter())
        got = SG.plan(agent, (1, 1), frozenset(), DOOR, pt, [BUTTON, BUTTON2], 0, [pt.rite])
        self.assertIsNotNone(got)
        self.assertEqual(got["way"], [(2, 5), (1, 4)])   # сначала вторая, потом кнопка
        self.assertEqual(got["door"], (1, 6))
        # и по плану правда дойти: шаги до двери, ни разу не наступив на ключ
        pos, macro = (1, 1), dict(got)
        macro["way"] = list(got["way"])
        for _ in range(30):
            a = SG.act(agent, pos, macro)
            self.assertIsNotNone(a)
            nxt = (pos[0] + SG.DIRS[a][0], pos[1] + SG.DIRS[a][1])
            self.assertNotEqual(mp[nxt], KEY)
            if macro.get("done"):
                self.assertEqual(nxt, (1, 6))
                break
            pos = nxt
        else:
            self.fail("до двери не дошёл")

    def test_no_plan_without_buttons(self):
        """Без кнопок ритуал не выполнить: плана нет."""
        mp = room()
        pt = door_model()
        agent = SimpleNamespace(map=mp, since={DOOR: Counter()}, grammar=True, now=200,
                                last_on={DOOR: 0}, n=Counter())
        self.assertIsNone(SG.plan(agent, (1, 1), frozenset(), DOOR, pt, [], 0, [pt.rite]))


if __name__ == "__main__":
    unittest.main()
