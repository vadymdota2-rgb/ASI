"""Шаг 6.3: опыт, нацеленный на непонятое (aim) — догадки над выражениями счёта."""

import json
import unittest

from asi import general
from asi.agents import subgoals as SG
from asi.agents.causal import CausalAgent
from asi.agents.envs import RIDDLE
from asi.arena import live

CFG = json.loads(general.CONFIG.read_text())["config"]


class TestAim(unittest.TestCase):
    def test_off_same(self):
        """aim=0 — прежний агент: жизнь та же, действие в действие."""
        seed = 4001
        rule = general.rules(seed)[1]
        acts = []
        for cfg in (dict(CFG), dict(CFG, aim=0)):
            a, out = CausalAgent(seed=seed, **cfg), []
            live(a, general.world(seed, rule), 600, lambda t, o, x, n: out.append(x))
            acts.append(out)
        self.assertEqual(acts[0], acts[1])

    def test_guess_plan(self):
        """Догадка «X − Y = 0, обе нажаты»: план есть, и у двери по счёту агента она верна."""
        seed = 4011
        rule = general.rules(seed)[1]
        a = CausalAgent(seed=seed, **dict(CFG, aim=200))
        env = general.world(seed, rule)
        live(a, env, 300)
        self.assertGreaterEqual(a.n[RIDDLE], 1)
        pt = a.pass_[RIDDLE]
        got = a._aimed(env.observe()["pos"], frozenset(env.observe()["inventory"]), RIDDLE, pt)
        self.assertIsNotNone(got)
        e, v = got["aim"]
        self.assertEqual(e[0], "lin")
        self.assertEqual(got["tries"], SG.EXPLORE_TRIES)

    def test_gate(self):
        """До aim попыток у двери — опытов-догадок нет (обычные опыты не теснятся)."""
        a = CausalAgent(seed=1, **dict(CFG, aim=200))
        self.assertFalse(a._aim_on(RIDDLE))
        a.n[RIDDLE] = 200
        self.assertTrue(a._aim_on(RIDDLE))

    def test_more_steps(self):
        """План опыта-догадки — до AIM_STEPS нажатий (обычный — MAX_STEPS)."""
        from asi.agents import causal
        self.assertGreater(causal.AIM_STEPS, SG.MAX_STEPS)

    def test_same_law(self):
        """Мир «X и Y поровну» (закон шага 6.1): с aim агент проходит чаще."""
        seed = 4011
        rule = general.rules(seed)[1]
        old = general.life(dict(CFG, aim=0), seed, rule, at=())
        new = general.life(dict(CFG, aim=200), seed, rule, at=())
        self.assertGreater(new[2][2], old[2][2])


if __name__ == "__main__":
    unittest.main()
