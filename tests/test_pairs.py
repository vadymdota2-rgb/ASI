"""Шаг 6.10: закон из двух равенств — опыт выбирается по счёту, что проверит больше живых
догадок (покрытие), пары — шире по значениям и с коэффициентом 2; Rust — бит в бит."""

import json
import random
import unittest

from asi import general
from asi.agents.causal import CausalAgent
from asi.agents.hypotheses import Passability
from asi.arena import live
from asi.rust import rules as RS

CFG = json.loads(general.CONFIG.read_text())["config"]


def lin(*cs):
    return ("lin", tuple(cs))


class TestPairs(unittest.TestCase):
    def test_off_same(self):
        """Без cover, pairvals и pair2 — жизнь та же действие в действие."""
        seed = 9962
        rule = general.rules(seed, general.HELDOUT68)[1]
        acts = []
        for cfg in (CFG, dict(CFG, cover=0.0, pairvals=0, pair2=False)):
            a, out = CausalAgent(seed=seed, **cfg), []
            live(a, general.world(seed, rule), 1500, lambda t, o, x, n: out.append(x))
            acts.append(out)
        self.assertEqual(acts[0], acts[1])

    def test_mass(self):
        """Заход к «11 − 17 = 0 и 11 − 19 = 3» от счёта 11:5, 17:2, 19:2 даёт 11:5, 17:5,
        19:2 — при нём верны и «11 − 17 = 0», и «11 − 19 = 3», и сама пара; веса — сумма."""
        marks = [11, 17, 19]
        a, b = lin((11, 1), (17, -1)), lin((11, 1), (19, -1))
        guesses = [((a, 0),), ((b, 3),), ((a, 0), (b, 3)), ((a, 1),)]
        weight = [1.0, 0.5, 0.25, 8.0]
        for native in (False, True):
            m = CausalAgent._cover_mass(marks, [a, b], guesses, weight, {11: 5, 17: 2, 19: 2}, native)
            self.assertEqual(m[2][0], 1.75)
            self.assertEqual(m[3][0], 8.5)                  # «11 − 17 = 1»: 17:4 — и «11 − 19 = 3» попутно

    def test_native_same(self):
        """Rust и Python — одно и то же до бита на случайных догадках и счёте."""
        if getattr(RS, "aim_cover", None) is None:
            self.skipTest("Rust-ядро не собрано")
        rng = random.Random(610)
        marks = [3, 11, 17, 19]
        one = [e for e in Passability._exprs(marks, True) if e[0] == "lin"]
        two = [e for e in one if len(e[1]) == 2]
        for _ in range(30):
            gs = [((rng.choice(one), rng.randint(-4, 4)),) for _ in range(25)]
            for _ in range(25):
                x, y = rng.sample(two, 2)
                if {m for m, _ in x[1]} != {m for m, _ in y[1]}:
                    gs.append(((x, rng.randint(-3, 3)), (y, rng.randint(-3, 3))))
            now = {m: rng.choice((0, 0, 1, 2, 5, 9, 30)) for m in marks}
            w = [rng.random() for _ in gs]
            self.assertEqual(CausalAgent._cover_mass(marks, one, gs, w, now, True),
                             CausalAgent._cover_mass(marks, one, gs, w, now, False))

    def test_pair2(self):
        """С pair2 в паре бывает и «2·X − Y»; без — только коэффициенты ±1. С pairvals —
        значения пары до ±pairvals («Z = X + 3»)."""
        class Stop(Exception):
            pass
        pt, marks = Passability(), [11, 17, 19]
        for kw in ({}, dict(pair2=True, pairvals=3)):
            a, seen = CausalAgent(seed=1, **dict(CFG, **kw)), []
            def cap(pt, marks, exprs, guesses, seen=seen):
                seen.extend(guesses)
                raise Stop
            a._aim_tried = cap
            with self.assertRaises(Stop):
                a._aimed_wide((0, 0), frozenset(), 0, pt, marks, 1)
            pairs = [g for g in seen if len(g) == 2]
            self.assertEqual(any(pt._level(e) == 2 for g in pairs for e, _ in g), bool(kw))
            self.assertEqual(max(abs(v) for g in pairs for _, v in g), 3 if kw else 1)

if __name__ == "__main__":
    unittest.main()
