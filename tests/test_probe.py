"""Шаг 4.60: знание без поведения (asi/probe.py)."""

import json
import unittest
from collections import Counter

from asi import compare, curriculum, probe
from asi.agents.causal import CausalAgent
from asi.agents.envs import RIDDLE
from asi.agents.grid import DIRS, STAY
from asi.arena import live


def _life(seed, steps, watch=None):
    cfg = json.loads(compare.CONFIG.read_text())["config"]
    env, rule = curriculum.world(seed, 10)
    agent = CausalAgent(seed=seed, **cfg)
    live(agent, env, steps, watch)
    return agent, env, rule


class _Fixed:
    """Модель двери, что всегда отвечает одно и то же."""

    def __init__(self, p):
        self.p = p

    def predict(self, inv, ctx=None):
        return self.p, 1.0


class TestProbe(unittest.TestCase):
    def test_clock(self):
        """Правило мира по виду агента (часы −1) даёт исход его настоящих попыток."""
        seen = []

        def watch(t, obs, a, nobs):
            if a == STAY:
                return
            d = DIRS[a]
            if env.cell((obs["pos"][0] + d[0], obs["pos"][1] + d[1])) != RIDDLE:
                return
            c = agent._context(RIDDLE)
            door = probe._Door(env, c["t"] - 1, {k: v - 1 for k, v in c["last"].items()},
                               Counter(c.get("counts", {})), obs["inventory"])
            seen.append(all(door._holds(q, RIDDLE) for q in env.riddle) == (nobs["pos"] != obs["pos"]))
        cfg = json.loads(compare.CONFIG.read_text())["config"]
        env, _ = curriculum.world(201, 10)
        agent = CausalAgent(seed=201, **cfg)
        live(agent, env, 1500, watch)
        self.assertGreater(len(seen), 40)
        self.assertGreaterEqual(sum(seen), len(seen) - 1)

    def test_constant_and_learned(self):
        agent, env, rule = _life(212, 1200)
        real = agent.pass_[RIDDLE]
        for p in (0.0, 1.0):                         # «всегда закрыто» и «всегда пустит» — 0.5
            agent.pass_[RIDDLE] = _Fixed(p)
            self.assertEqual(probe.probe(agent, env, rule, n=50)[0], 0.5)
        agent.pass_[RIDDLE] = real
        got = probe.probe(agent, env, rule, n=50)
        self.assertGreater(got[0], 0.6)
        self.assertEqual(got, probe.probe(agent, env, rule, n=50))   # свои случайные числа
        self.assertIsNone(probe.probe(CausalAgent(seed=1), env, rule))

    def test_reachable_hands(self):
        """Шаг 4.64: где взятый ключ остаётся навсегда, зонд не спрашивает о руках без него;
        blind — какая одна часть правила не выполнена, а модель говорит «пустит»."""
        import random
        agent, env, rule = _life(200, 1200)
        held, more = probe.hands(env)
        self.assertTrue(held)                        # к шагу 1200 ключи подняты
        self.assertTrue(set(held).isdisjoint(more))
        rng = random.Random(0)
        for _ in range(50):
            inv = probe.situation(rng, agent.now, sorted(probe.MARKS), more, RIDDLE, held)[2]
            self.assertTrue(held <= inv)
        blind = {}
        self.assertEqual(probe.probe(agent, env, rule, n=50, blind=blind), probe.probe(agent, env, rule, n=50))
        self.assertNotIn("has", blind)               # ключ в руках: без него ситуаций нет
        self.assertTrue(all(0 <= a <= n for a, n in blind.values()))
        old = {}
        probe.probe(agent, env, rule, n=50, blind=old, reach=False)
        self.assertIn("has", old)                    # прежняя мера спрашивала и о них
        env.capacity = 1                             # руки на один предмет — снова любые
        self.assertEqual(probe.hands(env)[0], frozenset())

    def test_why(self):
        """Шаг 4.65: answer — та гипотеза, что даёт прогноз; why — причины ложных «закрыто»
        (ответ зонда тот же); части по месту, а не по числу."""
        agent, env, rule = _life(205, 1200)
        pt = agent.pass_[RIDDLE]
        for inv, _, ctx in pt.hist[-20:]:
            name, cond, n = pt.answer(inv, ctx)
            self.assertAlmostEqual(pt._p(pt.hyps[name], cond), pt.predict(inv, ctx=ctx)[0])
        why = Counter()
        self.assertEqual(probe.probe(agent, env, rule, n=50, why=why), probe.probe(agent, env, rule, n=50))
        self.assertTrue(all(isinstance(k, str) for k in why))
        self.assertEqual(probe._rule_marks(("within", 11, 17)), {11})
        self.assertEqual(probe._rule_marks(("not", ("after", 17, 11))), {17, 11})
        self.assertEqual(probe._hyp_marks(("prog", ("dt", 17, "me"), ("in", 8))), {17})
        g, k, notes, bins = probe.knowledge(json.loads(compare.CONFIG.read_text())["config"], 10, 205, at=(600,), n=30, why=True)
        self.assertEqual(len(k), len(notes))
        self.assertEqual(len(bins), 5)                # надёжность прогноза (шаг 4.66)
        self.assertGreater(sum(n for n, _, _ in bins), 0)
        self.assertTrue(all(0 <= passed <= n and 0 <= sp <= n for n, passed, sp in bins))


if __name__ == "__main__":
    unittest.main()
