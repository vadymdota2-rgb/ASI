"""Шаг 4.57: Rust-ядро ритуалов (asi/rust) — бит в бит как Passability._cond на Python."""

import random
import unittest

from asi.agents.hypotheses import Passability
from asi.rust import rules as RS

ME, MARKS, ITEMS = 20, [4, 6, 8, 11], [5, 7]


def atom(rng):
    x, y = rng.sample(MARKS, 2)
    k = rng.randrange(12)
    if k == 0:
        return rng.choice(ITEMS), 1, 1
    if k == 1:
        p = rng.choice((8, 10, 12))
        lo = rng.randrange(p)
        return ("t", p), lo, rng.randrange(lo, p)
    if k == 2:
        return ("since", x, 16), 0, rng.randrange(1, 17)
    if k == 3:
        return ("try", 3), rng.randrange(3), 2
    if k == 4:
        return ("order", x), rng.randrange(2), 1
    if k == 5:
        return ("count", x, 3), rng.randrange(4), 3
    if k == 6:
        return ("after", x, y), rng.randrange(2), 1
    if k == 7:
        return ("prog", (rng.choice(("dt",)), x, rng.choice((y, "me"))), ("in", rng.choice((None, 6, 12)))), 1, 1
    if k == 8:
        return ("prog", ("n", x), ("mod", rng.choice((2, 3)))), rng.randrange(2), rng.randrange(1, 3)
    if k == 9:
        return ("in", ("since", x, 16), 0, rng.randrange(1, 10)), 1, 1
    if k == 10:
        return None, 0, 0
    return ("prog", ("dt", y, x), ("in", rng.randrange(3, 15))), 0, 0


def ctx(rng, t):
    last = {x: t - rng.randrange(1, 40) for x in MARKS + [ME] if rng.random() < 0.8}
    out = {"t": t, "last": last, "tries": rng.randrange(9), "me": ME}
    if rng.random() < 0.8:
        out["counts"] = {x: rng.randrange(5) for x in MARKS if rng.random() < 0.7}
    return out


def arith_atom(rng):
    """Части над выражениями счёта (шаг 6.2) вперемешку с прежними."""
    if rng.random() < 0.4:
        return atom(rng)
    xs = rng.sample(MARKS, rng.choice((2, 3)))
    e = ("nz", tuple(xs)) if rng.random() < 0.2 else ("lin", tuple((x, rng.choice((1, -1))) for x in xs))
    k = rng.randrange(3)
    if k == 0:
        lo = rng.randrange(-3, 4)
        return ("prog", e, ("val",)), *rng.choice(((lo, 10**6), (-10**6, lo), (lo, lo + rng.randrange(3))))
    return ("prog", e, (("ge", "eq")[k - 1], rng.randrange(-1, 4))), 1, 1


@unittest.skipIf(RS is None, "Rust-ядро не собрано")
class TestRust(unittest.TestCase):
    def test_arith_same_as_python(self):
        """Выражения над счётом (шаг 6.2): Rust = Python."""
        rng = random.Random(62)
        for _ in range(3000):
            rules = [("all", tuple(arith_atom(rng) for _ in range(rng.randrange(1, 6)))) for _ in range(rng.randrange(1, 4))]
            fast = RS.compile(rules)
            self.assertIsNotNone(fast)
            c = ctx(rng, rng.randrange(50, 500))
            inv = frozenset(i for i in ITEMS if rng.random() < 0.5)
            n = rng.randrange(0, 15)
            want = None
            for w in range(n):
                cw = dict(c, t=c["t"] + w)
                if any(Passability._cond(r, inv, cw) is True for r in rules):
                    want = w
                    break
            got = fast.first(inv, c["last"], c.get("counts", {}), c["me"], c["tries"], c["t"], n)
            self.assertEqual(got, want, (rules, c, inv, n))

    def test_same_as_python(self):
        rng = random.Random(3)
        for _ in range(3000):
            rules = [("all", tuple(atom(rng) for _ in range(rng.randrange(1, 6)))) for _ in range(rng.randrange(1, 4))]
            fast = RS.compile(rules)
            self.assertIsNotNone(fast)
            c = ctx(rng, rng.randrange(50, 500))
            inv = frozenset(i for i in ITEMS if rng.random() < 0.5)
            n = rng.randrange(0, 15)
            want = None
            for w in range(n):
                cw = dict(c, t=c["t"] + w)
                if any(Passability._cond(r, inv, cw) is True for r in rules):
                    want = w
                    break
            got = fast.first(inv, c["last"], c.get("counts", {}), c["me"], c["tries"], c["t"], n)
            self.assertEqual(got, want, (rules, c, inv, n))

    def test_outside_same_as_python(self):
        """Границы ритуала: какие части вне отрезка в каких отказах — как на Python."""
        rng = random.Random(5)
        for _ in range(500):
            fails = [(frozenset(i for i in ITEMS if rng.random() < 0.5), ctx(rng, rng.randrange(50, 500)))
                     for _ in range(rng.randrange(0, 20))]
            parts = [atom(rng) for _ in range(rng.randrange(1, 8))]
            got = RS.Situations(fails).outside(parts)
            want = []
            for a, lo, hi in parts:
                row = []
                for inv, c in fails:
                    v = Passability._cond(a, inv, c)
                    row.append(isinstance(v, str) or not lo <= v <= hi)
                want.append(row)
            self.assertEqual(got, want)
        self.assertIsNone(RS.Situations([]).outside([(("and", 4, 6), 0, 1)]))

    def test_unknown_parts_fall_back(self):
        self.assertIsNone(RS.compile([("all", ((("and", 4, 6), 0, 1),))]))
        self.assertIsNone(RS.compile([("order", 4)]))
        self.assertIsNone(RS.compile([("all", ((("t", 0), 0, 1),))]))   # деление на 0 — как в Python
        self.assertEqual(len(RS.compile([])), 0)


    def test_life_same_without_rust(self):
        """Жизнь агента на уровне 15 — те же действия с Rust-ядром и без него."""
        import json
        from pathlib import Path
        from unittest import mock

        from asi import curriculum as C
        from asi.agents import hypotheses as H
        from asi.agents import subgoals as SG
        from asi.agents.causal import CausalAgent

        cfg = json.loads((Path(H.__file__).parent / "improved.json").read_text())["config"]

        def life():
            env, _ = C.world(216, 15)
            agent, obs, acts = CausalAgent(seed=216, **cfg), env.observe(), []
            for _ in range(1500):
                a = agent.act(obs)
                nobs, r, ev = env.step(a)
                agent.learn(obs, a, r, nobs, ev)
                acts.append(a)
                obs = nobs
            return acts

        fast = life()
        with mock.patch.object(SG, "RS", None), mock.patch.object(H, "RS", None):
            slow = life()
        self.assertEqual(fast, slow)


    def test_ways_same_as_python(self):
        """Рост группы проходов для путей «ИЛИ» (шаг 4.76): Rust = Python на случайных
        проходах и отказах (и с пропусками — NaN)."""
        import numpy as np

        from asi.agents import hypotheses as H
        rng = random.Random(5)
        p = Passability(periods=16, events=True, compose=True, grammar=True, ritual=True, bounds=2, ways=True)
        p.marks.update(MARKS)
        checked = 0
        for _ in range(30):
            sits = [(frozenset(rng.sample(ITEMS, rng.randrange(3))), ctx(rng, 100 + 10 * i)) for i in range(14)]
            pos, fails = sits[:rng.randrange(4, 10)], sits[10:]
            V = H._Vals(p, pos, fails)
            self.assertIsNotNone(V.fast)
            for seed in range(len(pos)):
                allowed = np.array([rng.random() < 0.8 for _ in pos])
                allowed[seed] = True
                got = np.array(V.fast.grow(seed, [bool(x) for x in allowed]), bool)
                mask = np.zeros(len(pos), bool)          # тот же рост на Python
                mask[seed] = True
                X = np.nan_to_num(V.vp, nan=-1.0)
                for j in np.argsort((X != X[:, [seed]]).sum(axis=0), kind="stable"):
                    if j != seed and allowed[j]:
                        mask[j] = True
                        r = V.inside(mask)
                        if r is None or r.any():
                            mask[j] = False
                self.assertEqual(got.tolist(), mask.tolist())
                r = V.inside(mask)
                self.assertEqual(V.fast.any_inside(mask.tolist()), None if r is None else bool(r.any()))
                checked += int(mask.sum() > 1)
        self.assertGreater(checked, 10)          # и правда росли, а не стояли на seed

    def test_ways_life_same_without_rust(self):
        """Жизнь на уровне 17 (правило «ИЛИ») — те же действия с Rust-ядром путей и без него."""
        import json
        from pathlib import Path
        from unittest import mock

        from asi import curriculum as C
        from asi.agents import hypotheses as H
        from asi.agents import subgoals as SG
        from asi.agents.causal import CausalAgent
        from asi.arena import live

        cfg = json.loads((Path(H.__file__).parent / "improved.json").read_text())["config"]

        def life():
            env, _ = C.world(204, 17)
            agent, acts = CausalAgent(seed=204, **cfg), []
            live(agent, env, 1500, lambda t, obs, a, nobs: acts.append(a))
            return acts

        fast = life()
        with mock.patch.object(SG, "RS", None), mock.patch.object(H, "RS", None):
            slow = life()
        self.assertEqual(fast, slow)

if __name__ == "__main__":
    unittest.main()
