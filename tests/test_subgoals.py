"""План через подцели (шаг 4.41, asi/agents/subgoals.py): ритуал по частям — кнопки
по порядку, потом дверь; судит модель двери; идёт по кратчайшим путям в обход чужого."""

import random
import unittest
from collections import Counter
from types import SimpleNamespace

from asi.agents import subgoals as SG
from asi.agents.grid import BUTTON, BUTTON2, EMPTY, FOOD, KEY, WALL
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

    def test_paths_cache(self):
        """Общий кэш путей агента: повтор не ищет заново, перемена на карте его опустошает."""
        from asi.agents.causal import CausalAgent
        ag = CausalAgent(seed=0)
        ag._see(room())
        d = SG.Paths(ag.map, ag.paths)
        self.assertEqual(d((1, 1), (1, 3)), 4)          # в обход ключа по нижнему ряду
        self.assertIn((1, 1), ag.paths)
        self.assertIs(SG.Paths(ag.map, ag.paths).reach((1, 1)), ag.paths[(1, 1)])
        ag._see({(1, 3): EMPTY})                 # то же, что было: кэш цел
        self.assertIn((1, 1), ag.paths)
        ag._see({(2, 3): WALL})                  # перемена: кэш пуст, путь — заново
        self.assertEqual(ag.paths, {})
        self.assertIsNone(SG.Paths(ag.map, ag.paths)((1, 1), (1, 3)))   # обход закрыт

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


class TestBeyond(unittest.TestCase):
    """Что за дверью (шаг 4.44): дверь за дверью — выбирать ту, за которой еда, неизведанное
    или давно не виденное, а не ближнюю."""

    def corridor(self):
        """Три комнаты: A | D1 | B | D2 | C. Агент в B; A видел только что, C — давно."""
        mp = {}
        for j in range(11):
            for i in range(3):
                mp[(i, j)] = WALL if i in (0, 2) or j in (0, 10) else EMPTY
        mp[(1, 3)], mp[(1, 7)] = DOOR, DOOR + 1
        return mp

    def test_prospect(self):
        mp = self.corridor()
        near = SG.bfs(mp, (1, 5))
        seen = {c: (100 if c[1] < 3 else 10) for c in mp}
        a, c = SG.prospect(mp, seen, 101, (1, 3), near), SG.prospect(mp, seen, 101, (1, 7), near)
        self.assertEqual(a, (0, 0, 1))
        self.assertEqual(c, (0, 0, 91))
        self.assertGreater(c, a)                  # давно не виденная сторона — вероятнее еда
        mp[(1, 9)] = FOOD
        self.assertEqual(SG.prospect(mp, seen, 101, (1, 7), near)[0], 1)
        del mp[(1, 9)]                            # там ещё не был
        self.assertEqual(SG.prospect(mp, seen, 101, (1, 7), near)[1], 1)


class TestTrials(unittest.TestCase):
    """Опыт до первого прохода (шаг 4.42): серия нажатий, какой ещё не было; и опыт, где
    версии правила расходятся (4.43)."""

    def agent(self):
        return SimpleNamespace(map=room(), since={DOOR: Counter()}, grammar=True, now=200,
                               last_on={DOOR: 0}, n=Counter())

    def model(self, fails):
        p = Passability(periods=16, events=True, compose=True, grammar=True, ritual=True)
        p.timed = True
        p.marks.update({BUTTON, BUTTON2})
        for t, last, counts in fails:
            p.learn(frozenset(), False, {"t": t, "last": {**last, DOOR: 0}, "tries": 0, "me": DOOR,
                                         "counts": counts})
        return p

    def test_new_series(self):
        """Отказы были только «кнопка, потом сразу дверь»: опыт выбирает другое — нажать
        вторую кнопку, и не так, как раньше."""
        pt = self.model([(100 + 10 * i, {BUTTON: 98 + 10 * i}, {BUTTON: 1}) for i in range(4)])
        a = self.agent()
        got = SG.explore(a, (1, 1), frozenset(), DOOR, pt, [BUTTON, BUTTON2], random.Random(0))
        self.assertIsNotNone(got)
        self.assertEqual(got["door"], (1, 6))
        self.assertIn((2, 5), got["way"])             # вторая кнопка — её ещё не пробовал
        self.assertEqual(got["tries"], SG.EXPLORE_TRIES)
        old = SG.features(pt, [BUTTON, BUTTON2], frozenset(), pt.hist[0][2], 16)
        seq, k = [], 0
        at = (1, 1)
        for c in got["way"]:                      # та же ситуация прихода, что судил опыт
            k += 2 if c == at else SG.Paths(a.map)(at, c)
            seq.append((a.map[c], c, k))
            at = c
        new = SG.features(pt, [BUTTON, BUTTON2], frozenset(),
                          SG.arrive(a, DOOR, seq, got["len"]), 16)
        self.assertNotEqual(new, old)

    def test_bits(self):
        """Опыт, где версии правила расходятся (шаг 4.43). Пустило после «вторая кнопка,
        потом кнопка», не пускало после одной кнопки. Новизна выбрала бы одну вторую
        кнопку; ожидаемые биты — обе в обратном порядке: проверить, важен ли порядок.
        Повтор известной неудачи (одна кнопка) — почти ноль бит."""
        pt = self.model([(120 + 10 * i, {BUTTON: 118 + 10 * i}, {BUTTON: 1}) for i in range(4)])
        pt.learn(frozenset(), True, {"t": 100, "last": {BUTTON: 98, BUTTON2: 95, DOOR: 0}, "tries": 0,
                                     "me": DOOR, "counts": {BUTTON: 1, BUTTON2: 1}})
        a = self.agent()

        def bits(way):
            seq, k, at, d = [], 0, (1, 1), SG.Paths(a.map)
            for c in way:
                k += 2 if c == at else d(at, c)
                seq.append((a.map[c], c, k))
                at = c
            k += d(at, (1, 6))
            return sum(pt.info_gain(frozenset(), ctx=SG.arrive(a, DOOR, seq, k + w))
                       for w in range(SG.EXPLORE_TRIES))
        new = SG.explore(a, (1, 1), frozenset(), DOOR, pt, [BUTTON, BUTTON2], random.Random(0))
        got = SG.explore(a, (1, 1), frozenset(), DOOR, pt, [BUTTON, BUTTON2], random.Random(0), bits=True)
        self.assertEqual(new["way"], [(2, 5)])
        self.assertEqual(got["way"], [(1, 4), (2, 5)])
        self.assertGreater(bits(got["way"]), bits(new["way"]))
        self.assertGreater(bits(got["way"]), 4 * bits([(1, 4)]))

    def test_nothing_to_press(self):
        pt = self.model([])
        self.assertIsNone(SG.explore(self.agent(), (1, 1), frozenset(), DOOR, pt, [], random.Random(0)))


if __name__ == "__main__":
    unittest.main()
