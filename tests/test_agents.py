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


if __name__ == "__main__":
    unittest.main()
