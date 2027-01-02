"""Теория и привычка (шаги 4.72–4.73), склейка «ИЛИ» (4.70), честный счёт ролей (4.71)."""
import json
import unittest
from pathlib import Path

from asi import curriculum
from asi.agents.causal import CausalAgent
from asi.agents.dual import Dual
from asi.agents.grid import BUTTON, BUTTON2, RIDDLE
from asi.agents.hypotheses import Passability
from asi.arena import live


class Stub:
    """Модель с постоянным прогнозом: что предсказала и чему училась."""

    def __init__(self, p):
        self.p, self.seen, self.timed = p, [], True

    def predict(self, inv, when=None, ctx=None, simple=False, vote=False):
        return self.p, False

    def learn(self, inv, moved, ctx=None, planned=None, trial=False):
        self.seen.append((moved, trial))


class TestDual(unittest.TestCase):
    def test_trial_teaches_theory_only(self):
        d = Dual(Stub(0.5), Stub(0.5))
        d.learn(frozenset(), True, {"t": 1}, trial=True)
        self.assertEqual(d.theory.seen, [(True, True)])
        self.assertEqual(d.habit.seen, [])      # опыт против рецепта привычки её не учит
        self.assertEqual(len(d.diffs), 0)       # и в спор моделей не идёт
        d.learn(frozenset(), False, {"t": 2})
        self.assertEqual(d.habit.seen, [(False, False)])

    def test_belief_follows_better_forecaster(self):
        habit, theory = Stub(0.5), Stub(0.95)
        d = Dual(habit, theory)
        for _ in range(3):
            d.learn(frozenset(), True, {"t": 0})
        self.assertFalse(d.trusted)             # 3 × 0.64 ната — меньше MARGIN
        d.learn(frozenset(), True, {"t": 0})
        self.assertTrue(d.trusted)
        self.assertEqual(d.predict(frozenset())[0], 0.95)   # верит теории
        self.assertIs(d.timed, habit.timed)     # план — у привычки
        self.assertEqual(d.plan_p(0.9, frozenset()), 0.9)
        theory.p = 0.1
        self.assertEqual(d.plan_p(0.9, frozenset()), 0.1)   # теория ждёт отказа — не идти
        for _ in range(8):                      # теперь теория ошибается — вера уходит
            d.learn(frozenset(), True, {"t": 0})
        self.assertFalse(d.trusted)
        self.assertEqual(d.plan_p(0.9, frozenset()), 0.9)
        self.assertEqual(d.switches, 2)

    def test_setattr_reaches_both(self):
        d = Dual(Stub(0.5), Stub(0.5))
        d.track_info = True
        self.assertTrue(d.habit.track_info and d.theory.track_info)


def ctx(t, last, counts=None):
    return {"t": t, "last": {**last, RIDDLE: 0}, "tries": 0, "me": RIDDLE, "counts": counts or {}}


class TestJoinAndTrust(unittest.TestCase):
    def test_as_rite(self):
        p = Passability(periods=16, events=True, compose=True, grammar=True, ritual=True, bounds=2,
                        ways=True, orjoin=3)
        way = ("any", (("all", ((("order", BUTTON), 1, 1),)), ("all", ((("order", BUTTON2), 1, 1),))))
        part = ("in", ("since", BUTTON, 16), 0, 5)
        # «X И пути» — X сам по себе путь: части «ИЛИ» мимо
        self.assertEqual(p._as_rite(("and", part, way)), ("all", ((("since", BUTTON, 16), 0, 5),)))
        # числовая часть — отрезком, в котором была при проходах
        for t in (100, 113, 127):
            p.hist.append((frozenset(), True, ctx(t, {BUTTON: t - 1})))
        p.hist.append((frozenset(), False, ctx(140, {})))
        got = p._as_rite(("and", ("order", BUTTON), ("t", 12)))
        self.assertEqual(got, ("all", ((("order", BUTTON), 1, 1), (("t", 12), 4, 7))))
        self.assertIsNone(p._as_rite(("any", way[1])))

    def test_calib_caps_and_adds_record(self):
        p = Passability(trust=4)
        item = BUTTON
        p.add_item(item)
        h = p.hyps[item]
        h["counts"].clear()
        h["counts"][True] = [10, 10, 0]
        h["counts"][False] = [0, 6, 0]
        p.record["S"] = {True: [2, 8], False: [3, 4]}
        p._calib(item, "S")
        self.assertEqual(list(h["counts"][True]), [4 + 1, 4 + 4, 0])    # прожитое ≤ 4, счёт ≤ 4
        self.assertEqual(list(h["counts"][False]), [0 + 3, 4 + 4, 0])
        self.assertTrue(all(isinstance(x, int) for v in h["counts"].values() for x in v))


class TestDualLife(unittest.TestCase):
    def test_life_runs(self):
        """Агент с двумя моделями живёт на правиле «ИЛИ»; у загадки — Dual, прогноз — от веры."""
        cfg = json.loads(Path("asi/agents/improved.json").read_text(encoding="utf-8"))["config"]
        cfg.update(dual=True, bypath=True, other=4, orjoin=3, trust=4, wayjudge=3.0)
        env, _ = curriculum.world(204, 17)
        a = CausalAgent(seed=204, **cfg)
        live(a, env, 900)
        pt = a.pass_[RIDDLE]
        self.assertIsInstance(pt, Dual)
        self.assertGreaterEqual(len(pt.theory.hist), len(pt.habit.hist))   # теория — и на опытах
        self.assertEqual(pt.predict(frozenset())[0], pt.belief.predict(frozenset())[0])


class TestTieVote(unittest.TestCase):
    def test_vote_is_belief_only(self):
        """Голос веры (шаг 4.77): прогноз веры — среднее равных по потерям; план и учёба —
        первая из равных, и жизнь та же, что без голосования."""
        p = Passability(tievote=True)
        for item in (4, 6):
            p.add_item(item)
            p.hyps[item]["counts"].clear()
            p.hyps[item]["counts"][True] = [9, 10, 0]
            p.hyps[item]["counts"][False] = [0, 10, 0]
            p.hyps[item]["loss"] = 1.0
        for name in list(p.hyps):
            if name not in (4, 6):
                p.hyps[name]["loss"] = 50.0
        first = p.predict(frozenset({4}))[0]
        self.assertAlmostEqual(first, 9.5 / 11)
        self.assertAlmostEqual(p.predict(frozenset({4}), vote=True)[0], (9.5 / 11 + 0.5 / 11) / 2)
        cfg = json.loads(Path("asi/agents/improved.json").read_text(encoding="utf-8"))["config"]

        def life(**k):
            env, _ = curriculum.world(202, 16)
            a, acts = CausalAgent(seed=202, **dict(cfg, **k)), []
            live(a, env, 1200, lambda t, obs, x, nobs: acts.append(x))
            return acts
        self.assertEqual(life(), life(tievote=True))

if __name__ == "__main__":
    unittest.main()
