"""Шаг 6.8: закон с одного прохода — счёт с начала жизни без пропусков, догадки-равенства из
прохода (значение — из самого прохода), проверка сразу после прохода."""

import json
import unittest

from asi import general, probe
from asi.agents.causal import CausalAgent
from asi.agents.envs import RIDDLE
from asi.agents.hypotheses import NEVER, Passability, _exact
from asi.arena import live

CFG = json.loads(general.CONFIG.read_text())["config"]
ON = dict(CFG, fromstart=True, arith=7, calm=10.0, onepass=True)   # поколение 53


class TestOnePass(unittest.TestCase):
    def test_off_same(self):
        """Без fromstart ручка onepass выключена — жизнь та же действие в действие."""
        seed = 9483
        rule = general.rules(seed, general.HELDOUT67)[1]
        acts = []
        for cfg in (dict(CFG, fromstart=False, onepass=False), dict(CFG, fromstart=False, onepass=True)):
            a, out = CausalAgent(seed=seed, **cfg), []
            live(a, general.world(seed, rule), 1200, lambda t, o, x, n: out.append(x))
            acts.append(out)
        self.assertEqual(acts[0], acts[1])
        self.assertFalse(CausalAgent(seed=1, **dict(CFG, fromstart=False, onepass=True)).onepass)

    def test_exact(self):
        """Точный счёт: был прежний проход или счёт с начала жизни (whole)."""
        self.assertFalse(_exact({"last": {RIDDLE: NEVER}, "me": RIDDLE}))
        self.assertTrue(_exact({"last": {RIDDLE: 5}, "me": RIDDLE}))
        self.assertTrue(_exact({"last": {}, "me": RIDDLE, "whole": True}))
        a = CausalAgent(seed=1, **ON)
        self.assertTrue(a._context(RIDDLE).get("whole"))

    def test_guess_from_pass(self):
        """После прохода при счёте 11:4, 17:4, 19:5 — догадка «11 = 17 и 19 − 17 = 1» (пара),
        план — нажать 11, 17 по разу, 19 дважды (счёт мал)."""
        a = CausalAgent(seed=1, **ON)
        pt = Passability(arith=7, calm=10.0)
        pt.marks = {11, 17, 19}
        ctx = {"t": 100, "last": {RIDDLE: NEVER, 11: 98, 17: 97, 19: 99}, "me": RIDDLE, "whole": True,
               "tries": 0, "counts": {11: 4, 17: 4, 19: 5}}
        pt.hist = [(frozenset(), True, ctx)]
        seen = []
        import asi.agents.subgoals as SG
        real = SG.walk
        SG.walk = lambda ag, door, pos, inv, p, seq, rules, w: seen.append((list(seq), rules)) or None
        try:
            a._aimed_pass((0, 0), frozenset(), RIDDLE, pt)
        finally:
            SG.walk = real
        self.assertTrue(seen)
        first = seen[0][1][0][1]
        exprs = {(p[0][1], p[1]) for p in first}
        self.assertIn((("lin", ((11, 1), (17, -1))), 0), exprs)
        self.assertEqual(sorted(seen[0][0])[:2], [11, 17])

    def test_probe_most(self):
        """Проба знания: most = 3 — прежние ситуации число в число; больше — и счёт 4..most."""
        import random
        r1, r2 = random.Random(5), random.Random(5)
        for _ in range(50):
            self.assertEqual(probe.situation(r1, 500, [11, 17, 19], []), probe.situation(r2, 500, [11, 17, 19], [], most=3))
        rng = random.Random(1)
        big = max(max(probe.situation(rng, 500, [11, 17], [], most=6)[1].values(), default=0) for _ in range(300))
        self.assertGreater(big, 3)


if __name__ == "__main__":
    unittest.main()
