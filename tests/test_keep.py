"""Шаг 4.30: не ломать открытое — не топтать кнопку, которая закроет открытую дверь."""

import json
import unittest
from pathlib import Path

from asi import exam
from asi.agents.causal import KEEP_SURE, CausalAgent
from asi.agents.envs import BUTTON, BUTTON2, BUTTON3, RIDDLE

CUR = json.loads((Path(__file__).resolve().parent.parent / "asi/agents/improved.json").read_text())["config"]


def breaks(keep, seed=7009, steps=1500):
    """Сколько раз агент сам закрыл открытую дверь, наступив на кнопку (вторая половина жизни)."""
    env = exam.world(seed)[0]
    a = CausalAgent(seed=seed, **dict(CUR, keep=keep))
    obs, n = env.observe(), 0
    for t in range(steps):
        act = a.act(obs)
        before = all(env._holds(q) for q in env.riddle)
        nobs, r, ev = env.step(act)
        a.learn(obs, act, r, nobs, ev)
        if (t >= steps // 2 and before and not all(env._holds(q) for q in env.riddle)
                and env.cell(nobs["pos"]) in (BUTTON, BUTTON2, BUTTON3)):
            n += 1
        obs = nobs
    return n, a


class TestKeep(unittest.TestCase):
    def test_stops_trampling(self):
        """«Y не позже 8 шагов после X»: без keep агент сам закрывает себе дверь, с keep — нет."""
        off, _ = breaks(0)
        on, a = breaks(8)
        self.assertGreater(off, 3)
        self.assertLess(on, off / 2)
        self.assertGreaterEqual(a.hits[RIDDLE], KEEP_SURE)        # правило понято

    def test_unsure_door_not_kept(self):
        """Дверь, где прогнозы не сбываются, не бережётся: модель неполна."""
        a = CausalAgent(seed=1, **dict(CUR, keep=8))
        a.hits[RIDDLE] = KEEP_SURE - 0.1
        a.outcomes[RIDDLE] = {True, False}
        a.pass_[RIDDLE].timed = True
        self.assertEqual(a._breakers(frozenset(), {BUTTON, BUTTON2}), set())


if __name__ == "__main__":
    unittest.main()
