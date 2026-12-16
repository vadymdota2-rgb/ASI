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


if __name__ == "__main__":
    unittest.main()
