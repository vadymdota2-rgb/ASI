"""Шаг 4.31: план с настоящей памятью — нажатие, сделанное только что, план видит с его возрастом."""

import json
import unittest
from pathlib import Path

from asi import exam
from asi.agents.causal import CausalAgent
from asi.agents.envs import BUTTON, BUTTON2, BUTTON3

CUR = json.loads((Path(__file__).resolve().parent.parent / "asi/agents/improved.json").read_text())["config"]


def life(carry, seed=7005, steps=1200):
    """Еда и нажатия кнопок во второй половине жизни."""
    env = exam.world(seed)[0]
    # ритуал (шаг 4.38) петлю тоже снимает — без carry 44 еды; опыты (4.42, 4.43) тоже —
    # 23 и 27 еды; поход за неиспробованным (fetch, 4.78) — 20; счёт с начала жизни (fromstart,
    # 6.8) — 28; здесь меряется сам carry
    a = CausalAgent(seed=seed, **dict(CUR, carry=carry, ritual=False, trials=False, split=False, fetch=0,
                                      fromstart=False))
    obs, food, presses = env.observe(), 0, 0
    for t in range(steps):
        act = a.act(obs)
        nobs, r, ev = env.step(act)
        a.learn(obs, act, r, nobs, ev)
        if t >= steps // 2:
            food += ev["ate"]
            presses += nobs["pos"] != obs["pos"] and env.cell(nobs["pos"]) in (BUTTON, BUTTON2, BUTTON3)
        obs = nobs
    return food, presses


class TestCarry(unittest.TestCase):
    def test_no_button_loop(self):
        """Мир 7005: без carry агент сотни шагов качается «кнопка — шаг — кнопка» (план
        «нажать и через 10 шагов проверить» начинался с нового нажатия), с carry — ест."""
        food_off, presses_off = life(False)
        food_on, presses_on = life(True)
        self.assertEqual(food_off, 0)
        self.assertGreater(presses_off, 200)
        self.assertGreater(food_on, 10)
        self.assertLess(presses_on, presses_off / 4)

    def test_recent_events(self):
        """Недавние события плана: только те, за которыми следит план (trig), не старше
        max_wait, новые первыми, с возрастом как у события, на которое план только что
        вступил (нажал на прошлом шаге — возраст 0), и без нажатий в плане (k = 0)."""
        a = CausalAgent(seed=1, **dict(CUR, carry=True))
        a.now, a.slots = 101, 2
        a.last_on = {BUTTON: 100, BUTTON2: 95, BUTTON3: 97, 0: 100}
        self.assertEqual(a._recent({BUTTON, BUTTON2, BUTTON3}), ((BUTTON, 0, 0), (BUTTON3, 3, 0)))
        self.assertEqual(a._recent({BUTTON2}), ((BUTTON2, 5, 0),))
        a.now = 100 + a.max_wait + 2
        self.assertIsNone(a._recent({BUTTON}))


if __name__ == "__main__":
    unittest.main()
