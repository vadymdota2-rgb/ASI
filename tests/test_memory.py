"""Память правил (опыт между мирами): формы, фора, запись уроков."""

import json
import unittest

from asi.agents.hypotheses import Passability
from asi.agents.memory import RuleMemory, lessons, shape


class TestMemory(unittest.TestCase):
    def test_shape_forgets_cells(self):
        self.assertEqual(shape(("order", 11)), shape(("order", 17)))
        self.assertEqual(shape(("and", 4, ("order", 11))), "and(item,order)")
        self.assertEqual(shape(("and", ("order", 11), 6)), "and(item,order)")   # порядок частей неважен
        self.assertEqual(shape(("prog", ("dt", 11, "me"), ("in", 8))), "prog:dt-me:in8")
        self.assertEqual(shape(("prog", ("n", 11), ("mod", 2))), "prog:n:mod2")
        self.assertEqual(shape(None), "none")

    def test_familiar_forms(self):
        m = RuleMemory()
        self.assertEqual(m.familiar(3), [])
        for _ in range(3):
            m.record([("and", 4, ("order", 11))])
        m.record([("and", ("since", 11, 16), ("order", 17))])
        m.record([("after", 11, 17)])                                # простые — не склейки
        self.assertEqual(m.familiar(5), [("item", "order")])        # 1 из 5 — не привычка
        self.assertEqual(m.familiar(5, share=0.2), [("item", "order"), ("order", "since")])
        self.assertEqual(m.familiar(1), [("item", "order")])
        again = RuleMemory.from_json(json.loads(json.dumps(m.to_json())))
        self.assertEqual(again.familiar(5), m.familiar(5))
        self.assertEqual(again.atoms["order"], 4)

    def test_recall_composes_not_believes(self):
        """Знакомая форма собирается сразу, но стартует без форы: судит опыт."""
        ME, A, B = 20, 11, 17
        pt = Passability(periods=8, events=True, compose=True, grammar=True,
                         recall=[("after", "order")])
        pt.go_timed()
        pt.add_item(("order", A))
        pt.add_item(("after", B, A))
        last, t = {ME: 0, A: 3, B: 5}, 6
        for _ in range(5):
            t += 2
            pt.learn(frozenset(), False, {"t": t, "last": dict(last), "tries": 0, "me": ME,
                                          "rare": frozenset((A, B, ME)), "counts": {}})
        pair = [n for n in pt.hyps if isinstance(n, tuple) and n[0] == "and"
                and {("order", A), ("after", B, A)} <= set(Passability.parts(n))]
        self.assertTrue(pair)                                        # собрана с первых попыток
        none = pt.hyps[None]["loss"]
        self.assertGreaterEqual(pt.hyps[pair[0]]["loss"], none - 1e-9)   # без форы

    def test_lessons_need_understanding(self):
        """Мир учит, только если дверь прошли и составное правило объясняет опыт."""
        class Agent:
            pass
        ME, A = 20, 11
        pt = Passability(periods=8, events=True, compose=True)
        pt.go_timed()
        pt.add_item(("order", A))
        import random
        rng = random.Random(1)
        last, t = {ME: 0}, 1
        for _ in range(80):
            t += rng.randint(1, 3)
            if rng.random() < 0.5:
                last[A] = t
                t += rng.randint(1, 3)
            moved = last.get(A, -1) > last[ME]
            pt.learn(frozenset(), moved, {"t": t, "last": dict(last), "tries": 0, "me": ME})
            if moved:
                last[ME] = t
        a = Agent()
        a.pass_ = {ME: pt}
        self.assertEqual(lessons(a), [("order", A)])
        a.pass_ = {ME: Passability()}                                # не было правила — нет урока
        self.assertEqual(lessons(a), [])


if __name__ == "__main__":
    unittest.main()
