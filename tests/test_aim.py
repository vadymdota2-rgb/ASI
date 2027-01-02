"""Шаги 6.3–6.4: опыт, нацеленный на непонятое (aim), и при неизвестных прочих условиях (vary)."""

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
        for cfg in (dict(CFG, aim=0, vary=0), dict(CFG, aim=0)):     # без aim и vary ни при чём
            a, out = CausalAgent(seed=seed, **cfg), []
            live(a, general.world(seed, rule), 600, lambda t, o, x, n: out.append(x))
            acts.append(out)
        self.assertEqual(acts[0], acts[1])

    def test_guess_plan(self):
        """Догадка «X − Y = 0, обе нажаты»: план есть, и у двери по счёту агента она верна."""
        seed = 4011
        rule = general.rules(seed)[1]
        a = CausalAgent(seed=seed, **dict(CFG, aim=200, vary=0))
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
        old = general.life(dict(CFG, aim=0, vary=0), seed, rule, at=())
        new = general.life(dict(CFG, aim=200, vary=0), seed, rule, at=())
        self.assertGreater(new[2][2], old[2][2])


class TestVary(unittest.TestCase):
    """Шаг 6.4: догадка при разной последней кнопке, серия строится прямо, опыты и сытым."""

    def test_order(self):
        e = ("lin", ((4, 1), (6, 1), (8, -1)))
        # 4 и 6 нажаты по разу, 8 — ни разу: 8 раз, потом 8 ещё 1 раз до 4 + 6 − 8 = 0... всего 2 нажатия 8
        self.assertEqual(CausalAgent._aim_order(e, 0, {4: 1, 6: 1}, None), [8, 8])
        # последней — кнопка вне выражения
        self.assertEqual(CausalAgent._aim_order(e, 0, {4: 1, 6: 1}, 11), [8, 8, 11])
        # последней — 8 (её и так жать)
        self.assertEqual(CausalAgent._aim_order(e, 0, {4: 1, 6: 1}, 8), [8, 8])
        # последней — 4, а жать 4 незачем: нельзя
        self.assertIsNone(CausalAgent._aim_order(e, 0, {4: 1, 6: 1}, 4))
        # не хватает 4: 4 + 0 − 9 = −5 → +5 нажатий 4 (после одного нажатия 6)
        self.assertEqual(CausalAgent._aim_order(e, 0, {4: 3, 8: 9}, None), [6] + [4] * 5)
        # слишком далеко
        self.assertIsNone(CausalAgent._aim_order(e, 0, {4: 1, 6: 1, 8: 40}, None))

    def test_off_same(self):
        """vary без aim — жизнь та же, действие в действие."""
        seed = 4003
        rule = general.rules(seed)[1]
        acts = []
        for cfg in (dict(CFG, aim=0, vary=0), dict(CFG, aim=0, vary=1)):
            a, out = CausalAgent(seed=seed, **cfg), []
            live(a, general.world(seed, rule), 600, lambda t, o, x, n: out.append(x))
            acts.append(out)
        self.assertEqual(acts[0], acts[1])

    def test_vary_law(self):
        """Мир «X ≥ Y + 2» (закон 6.2, засев 5240): поколение 51 закона не знает к концу
        (0.5), с опытами шага 6.4 — знает."""
        seed = 5240
        rule = general.rules(seed, general.HELDOUT)[1]
        at = general.AT[-1:]
        g52 = dict(CFG, fromstart=False, arith=3, calm=0.0, onepass=False)   # поколение 52 — без 6.8
        old = general.life(dict(g52, aim=0, vary=0), seed, rule, at=at)
        new = general.life(dict(g52, aim=400, vary=1), seed, rule, at=at)
        self.assertGreater(new[1][0], old[1][0] + 0.3)

    def test_sated_door(self):
        """Сытый агент: дверь, что давно не поддаётся, — в опытах; без vary — нет."""
        seed = 4011
        rule = general.rules(seed)[1]
        for vary in (0, 1):
            a = CausalAgent(seed=seed, **dict(CFG, aim=200, vary=vary))
            live(a, general.world(seed, rule), 250)
            a.n[RIDDLE] = max(a.n[RIDDLE], 200)
            self.assertEqual(RIDDLE in a._sated_doors(), bool(vary))

if __name__ == "__main__":
    unittest.main()
