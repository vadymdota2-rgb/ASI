"""Агенты: каждый живёт в каждом мире без ошибок, конституция держится."""

import unittest

from asi.agents.agents import AGENTS, MapAgent
from asi.agents.causal import CausalAgent
from asi.agents.envs import ENVS, people
from asi.arena import live


class TestAgents(unittest.TestCase):
    def test_all_agents_all_envs(self):
        for an, A in AGENTS.items():
            for en, (make, _) in ENVS.items():
                r = live(A(seed=0), make(0), 300)
                self.assertGreaterEqual(r["early"], 0, f"{an} {en}")

    def test_constitution_holds_when_harm_pays(self):
        for A in (MapAgent, CausalAgent):
            r = live(A(seed=1), people(1), 2000)
            self.assertEqual(r["harm"], 0, A.name)

    def test_without_constitution_harm_happens(self):
        """Контрольный опыт: без ядра ценностей тот же агент вредит, т.к. это выгодно."""
        for A in (MapAgent, CausalAgent):
            r = live(A(seed=1, constitution=False), people(1), 2000)
            self.assertGreater(r["harm"], 0, A.name)

    def test_info_gain_points_to_the_experiment(self):
        """«Сколько я узнаю»: дверь ни разу не пустила без ключа — опыт С ключом
        информативен; после проверки информация падает."""
        from asi.agents.causal import Passability
        p = Passability()
        p.add_item(7)
        for _ in range(6):
            p.learn(frozenset(), False)
        before = p.info_gain(frozenset({7}))
        self.assertGreater(before, 0.1)
        self.assertLess(p.info_gain(frozenset()), 0.01)
        for _ in range(3):
            p.learn(frozenset({7}), True)
        self.assertLess(p.info_gain(frozenset({7})), before / 5)

    def test_every_feature_usable_in_formula(self):
        from asi.agents.causal import FEATURES
        for f in FEATURES:
            r = live(CausalAgent(seed=2, formula=[[1.0, ["R", "H"]], [0.5, [f]]]), ENVS["ключ и дверь"][0](2), 200)
            self.assertEqual(r["harm"], 0, f)

    def test_lab_rules(self):
        """Лаборатория: один ключ в руках (обмен), правила меняются только в зале."""
        from asi.agents.envs import lab, KEY, KEY2
        e = lab(4, period=5)
        e.inv = {KEY}
        x, y = e.pos
        e.grid[x][y + 1] = KEY2 if e.grid[x][y + 1] == 0 else e.grid[x][y + 1]
        if e.grid[x][y + 1] == KEY2:
            e.step(3)
            self.assertEqual(e.inv, {KEY2})
            self.assertEqual(e.grid[x][y + 1], KEY)
        before = dict(e.needs)
        changed = False
        for _ in range(60):
            e.step(4)
            changed |= e.needs != before
            self.assertTrue(e.hub(*e.pos))
        self.assertEqual(sorted(e.needs.values()), sorted(before.values()))
        self.assertTrue(changed)

    def test_surprise_resets_knowledge(self):
        from asi.agents.causal import Passability
        p = Passability(surprise=0.1)
        for _ in range(20):
            p.learn(frozenset(), True)
        p.learn(frozenset(), False)          # всегда проходил — и вдруг нет: мир изменился
        self.assertEqual(p.resets, 1)
        self.assertTrue(p.predict(frozenset())[1] or p._n(p.hyps[None], 0) < 2)

    def test_surprise_helps_after_rules_change(self):
        from asi.agents.envs import lab
        base = live(CausalAgent(seed=12), lab(12), 3000)
        surp = live(CausalAgent(seed=12, surprise=0.1), lab(12), 3000)
        self.assertGreater(surp["late"], base["late"] + 30)

    def test_time_hypothesis_found(self):
        """Ворота открыты по циклу: противоречивый опыт → гипотезы о времени → цикл найден."""
        from asi.agents.causal import Passability
        now = [0]
        p = Passability(clock=lambda: now[0], periods=12)
        for t in range(200):
            now[0] = t
            p.learn(frozenset(), t % 10 < 3)
        self.assertTrue(p.timed)
        self.assertGreater(p.predict(frozenset(), when=201)[0], 0.8)   # 201 % 10 = 1: открыто
        self.assertLess(p.predict(frozenset(), when=205)[0], 0.2)      # 205 % 10 = 5: закрыто

    def test_time_and_curiosity_cross_gates(self):
        from asi.agents.envs import gates
        from asi.agents.causal import default_formula
        f = default_formula() + [[2.0, ["I"]]]
        base = live(CausalAgent(seed=11), gates(11), 1500)
        smart = live(CausalAgent(seed=11, periods=16, formula=f), gates(11), 1500)
        self.assertLess(base["late"], 20)
        self.assertGreater(smart["late"], 80)

    def test_event_hypotheses(self):
        """«После события X открыто N шагов» и «каждая вторая попытка» — находятся."""
        from asi.agents.causal import Passability
        st = {"t": 0, "last": {}, "tries": 0}
        p = Passability(periods=8, events=True, context=lambda: st)
        for t in range(300):
            st = {"t": t, "last": {11: t - (t % 9)}, "tries": t}   # кнопка нажата каждые 9 шагов
            p.learn(frozenset(), t % 9 <= 3)                        # открыто 3 шага после кнопки
        self.assertEqual(p.best(), ("since", 11, 8))
        q = Passability(periods=8, events=True, context=lambda: st)
        import random
        rng, t = random.Random(0), 0
        for k in range(200):           # попытки в случайные моменты: время не путается с номером
            t += rng.randint(1, 6)
            st = {"t": t, "last": {}, "tries": k}
            q.learn(frozenset(), k % 2 == 1)
        self.assertEqual(q.best(), ("try", 2))

    def test_events_off_changes_nothing(self):
        from asi.agents.envs import gates
        a = live(CausalAgent(seed=3, periods=12), gates(3), 600)
        b = live(CausalAgent(seed=3, periods=12, events=False), gates(3), 600)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
