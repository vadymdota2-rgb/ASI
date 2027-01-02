"""Шаг 6.2: выражения над счётом нажатий — кирпичи изобретения и границы ритуала (arith)."""

import json
import unittest

from asi import general
from asi.agents.causal import CausalAgent
from asi.agents.envs import RIDDLE
from asi.agents.hypotheses import Passability as P
from asi.arena import live


class TestArith(unittest.TestCase):
    def test_values(self):
        ctx = {"counts": {4: 3, 6: 1}, "last": {}}
        self.assertEqual(P._prog(("prog", ("lin", ((4, 1), (6, -1))), ("val",)), ctx), 2)
        self.assertIs(P._prog(("prog", ("lin", ((4, 1), (6, 1), (8, 1))), ("ge", 4)), ctx), True)
        self.assertIs(P._prog(("prog", ("lin", ((4, 1), (8, -1))), ("eq", 2)), ctx), False)
        self.assertEqual(P._prog(("prog", ("nz", (4, 6, 8)), ("val",)), ctx), 2)
        self.assertEqual(P._prog(("prog", ("nz", (4, 6, 8)), ("val",)), {"last": {}}), 0)

    def test_exprs(self):
        """Три кнопки: 4 пары × 3 знака + 7 троек + «сколько нажато» = 17; без «все минус»."""
        ex = P._exprs((4, 6, 8))
        self.assertEqual(len(ex), 17)
        self.assertEqual(len(set(ex)), 17)
        self.assertNotIn(("lin", ((4, -1), (6, -1))), ex)
        self.assertIn(("nz", (4, 6, 8)), ex)
        self.assertEqual(P._exprs((4,)), [])

    def test_off_same(self):
        """arith=0 — прежний агент (кирпичей над выражениями нет)."""
        p = P(arith=0)
        self.assertEqual(p.arith, 0)

    def test_learns_more(self):
        """Мир «X нажата чаще Y» (закон вне прежнего языка, шаг 6.1): без arith агент не
        проходит вовсе, с arith — понял правило и держит в модели часть над выражением."""
        seed = 4016
        kind, rule, _ = general.rules(seed)
        self.assertEqual(kind, "more")
        # поколение 52: с 53-го счёт с начала жизни (fromstart) и «повторить проход» (onepass)
        # пускают и без arith — здесь меряется сам язык выражений
        cfg = dict(json.loads(general.CONFIG.read_text())["config"], fromstart=False, calm=0.0, onepass=False)
        old = general.life(dict(cfg, arith=0), seed, rule, at=())
        new = general.life(dict(cfg, arith=3), seed, rule, at=())
        self.assertFalse(old[0])
        self.assertTrue(new[0])
        self.assertGreater(new[2][2], old[2][2] + 20)    # проходов во второй половине жизни
        a = CausalAgent(seed=seed, **dict(cfg, arith=3))
        live(a, general.world(seed, rule), general.STEPS)
        pt = a.pass_[RIDDLE]
        pt = getattr(pt, "habit", pt)
        self.assertIn("lin", str([pt.rite, list(pt.hyps)]))

if __name__ == "__main__":
    unittest.main()
