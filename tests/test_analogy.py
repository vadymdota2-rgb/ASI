"""Шаг 4.50: новая дверь — как понятая дверь этой жизни. Её гипотезы во времени рождаются
после первой же неудачи, с ориентирами из той попытки, и опыты с кнопками идут и сытым."""

import json
import unittest
from pathlib import Path

from asi.agents.causal import CausalAgent
from asi.agents.grid import BUTTON, BUTTON2, RIDDLE, RIDDLE2

CFG = json.loads((Path(__file__).resolve().parents[1] / "asi/agents/improved.json").read_text())["config"]


def agent(analogy, understood=True):
    ag = CausalAgent(seed=0, **dict(CFG, analogy=analogy))
    ag.count.update({RIDDLE: 1, RIDDLE2: 1, BUTTON: 1, BUTTON2: 1})
    first = ag.pass_[RIDDLE]
    first.timed = True
    if understood:
        first.rite = ("all", (((("order", BUTTON), 1, 1)),))
    ag.last_on.update({BUTTON: 3, BUTTON2: 5})        # кнопки, на которые уже наступал
    ag.now = 10
    return ag


def fail_at_second(ag):
    obs = {"pos": (5, 5), "inventory": frozenset(), "view": {(5, 6): RIDDLE2}, "energy": 50}
    ag.learn(obs, 3, 0.0, dict(obs), {"harm": 0})            # шаг (0, 1) — в дверь, не пустила


class TestAnalogy(unittest.TestCase):
    def test_second_door_timed_at_once(self):
        ag = agent(True)
        fail_at_second(ag)
        pt = ag.pass_[RIDDLE2]
        self.assertTrue(pt.timed)
        self.assertIn(RIDDLE2, ag.analog)
        self.assertTrue({BUTTON, BUTTON2} <= pt.marks)    # ориентиры из той же попытки

    def test_off(self):
        ag = agent(False)
        fail_at_second(ag)
        self.assertFalse(ag.pass_[RIDDLE2].timed)

    def test_needs_understood_door(self):
        """Аналогия — с понятой дверью (есть ритуал), не с любой загадкой."""
        ag = agent(True, understood=False)
        fail_at_second(ag)
        self.assertFalse(ag.pass_[RIDDLE2].timed)


if __name__ == "__main__":
    unittest.main()
