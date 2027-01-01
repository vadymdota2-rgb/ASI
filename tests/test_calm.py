"""Шаг 6.6: закон из нескольких проходов — застой по доводу (calm), память проходов сквозь
смену модели, равенство по точным проходам."""

import json
import unittest

from asi import general
from asi.agents.causal import CausalAgent
from asi.agents.envs import RIDDLE
from asi.agents.hypotheses import NEVER, Passability
from asi.arena import live

CFG = json.loads(general.CONFIG.read_text())["config"]
E = ("lin", ((11, -2), (17, 1), (19, 1)))


def ctx(t, c, me=True):
    return {"t": t, "last": {RIDDLE: t - 5 if me else NEVER, 11: t - 1, 17: t - 2, 19: t - 3},
            "me": RIDDLE, "counts": c, "tries": 0}


class TestCalm(unittest.TestCase):
    def test_off_same(self):
        """calm=0 — жизнь та же действие в действие."""
        seed = 9058
        rule = general.rules(seed, general.HELDOUT65)[1]
        acts = []
        for cfg in (dict(CFG, arith=7, virgin=100), dict(CFG, arith=7, virgin=100, calm=0.0)):
            a, out = CausalAgent(seed=seed, **cfg), []
            live(a, general.world(seed, rule), 1500, lambda t, o, x, n: out.append(x))
            acts.append(out)
        self.assertEqual(acts[0], acts[1])

    def test_archive_survives(self):
        """Проходы помнятся сквозь смену модели (_become), и только с calm."""
        for calm in (0.0, 10.0):
            pt = Passability(calm=calm)
            pt.learn(frozenset(), True, ctx(10, {11: 1, 17: 1, 19: 1}))
            pt._become(pt._newcomer()["model"])
            self.assertEqual(len(pt.archive), 1 if calm else 0)

    def test_equality_from_archive(self):
        """Во всех точных проходах 17 + 19 = 2·11, в отказах — нет: равенство в ритуале; первый
        проход (счёт неточен) в счёт не идёт."""
        pt = Passability(calm=10.0, arith=7)
        pt.marks = {11, 17, 19}
        pt.archive = {t: (frozenset(), ctx(t, c, me=t > 100)) for t, c in (
            (100, {11: 93, 17: 137, 19: 44}), (200, {11: 3, 17: 3, 19: 3}), (300, {11: 1, 17: 0, 19: 2}),
            (400, {11: 17, 17: 17, 19: 17}), (500, {11: 2, 17: 3, 19: 1}), (600, {11: 4, 17: 1, 19: 7}))}
        pos = [pt.archive[600]]
        pt.hist = [(frozenset(), False, ctx(700 + i, {11: 2 + i % 3, 17: 1, 19: 4})) for i in range(20)]
        parts = [(("count", 11, 3), 1, 3)]
        cut = pt._arith_cut(pos, parts, sorted(pt.marks), most=4)
        eq = [p for p in cut if p[1] == p[2]]
        self.assertTrue(any(p[0][1] in (E, ("lin", ((11, 2), (17, -1), (19, -1)))) and p[1] == 0 for p in eq), cut)

    def test_stuck_needs_nats(self):
        """С calm застой сбрасывает модель, только если она ждала проходов."""
        for calm, reset in ((10.0, False), (0.0, True)):
            pt = Passability(calm=calm, stuck=5, verify=1.0)
            pt.wet, pt.dry = 20, 4
            pt.predict = lambda inv, ctx=None, **k: (0.01, None)    # ждёт отказа
            ch = pt.changes
            pt.learn(frozenset(), False, ctx(50, {}))
            self.assertEqual(pt.changes, ch + reset)


    def test_tier_off_same(self):
        """tier=0 — широкие догадки как в шаге 6.5 (действие в действие)."""
        seed = 9058
        rule = general.rules(seed, general.HELDOUT65)[1]
        acts = []
        for cfg in (dict(CFG, arith=7, virgin=100), dict(CFG, arith=7, virgin=100, tier=0)):
            a, out = CausalAgent(seed=seed, **cfg), []
            live(a, general.world(seed, rule), 1500, lambda t, o, x, n: out.append(x))
            acts.append(out)
        self.assertEqual(acts[0], acts[1])

    def test_tier_narrow_first(self):
        """С tier=3 два раза из трёх — узкий перебор; широкий — без одиночных догадок уровня 1."""
        a = CausalAgent(seed=1, **dict(CFG, arith=7, tier=3))
        calls = []
        a._aimed_wide = lambda *x, **k: calls.append("wide")
        orig = CausalAgent._aimed

        def spy(self, *x, narrow=False, **k):
            if narrow:
                calls.append("narrow")
                return None
            return orig(self, *x, narrow=narrow, **k)
        from unittest import mock
        pt = Passability(arith=7)
        pt.marks = {11, 17}
        with mock.patch.object(CausalAgent, "_aimed", spy):
            for _ in range(3):
                a._aimed((0, 0), frozenset(), RIDDLE, pt)
        self.assertEqual(calls, ["narrow", "wide", "narrow", "wide", "wide"])


if __name__ == "__main__":
    unittest.main()
