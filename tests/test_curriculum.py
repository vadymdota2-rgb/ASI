"""Учебный план (шаг 4.36): мир растёт с агентом, уровни честно собираются."""

import random
import unittest

from asi import curriculum as C
from asi import exam
from asi import words as W
from asi.agents.grid import KEY3, RIDDLE
from asi.agents.words import Lexicon
from asi.life import Life


class TestLevels(unittest.TestCase):
    def test_worlds_follow_level(self):
        for level in range(1, len(C.LEVELS) + 2):
            k, kinds, n, _, green = C.spec(level)
            for s in range(10):
                env, rule = C.world(100 + s, level)
                self.assertEqual(len(rule), k)
                self.assertTrue(all(exam.part_kind(q) in kinds for q in rule))
                self.assertEqual(env.n, n)
                self.assertTrue(any(RIDDLE in row for row in env.grid))
                if green:
                    self.assertTrue(any(KEY3 in row for row in env.grid))
        self.assertIn("4 части", C.describe(8))
        self.assertIn("7 частей", C.describe(len(C.LEVELS)))

    def test_feasible(self):
        from asi.agents.grid import BUTTON, BUTTON2
        self.assertTrue(C.feasible([("order", BUTTON), ("after", BUTTON2, BUTTON)]))
        self.assertTrue(C.feasible([("count", BUTTON, 2), ("odd", BUTTON)]))      # 3 нажатия
        self.assertFalse(C.feasible([("order", BUTTON), ("not", ("order", BUTTON))]))
        for s in range(20):                       # миры высших уровней проходимы
            self.assertTrue(C.feasible(C.world(300 + s, len(C.LEVELS))[1]))

    def test_old_exam_rules_unchanged(self):
        a = [exam.make_rule(random.Random(s)) for s in range(50)]
        b = [exam.make_rule(random.Random(s), None, None) for s in range(50)]
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            exam.make_rule(random.Random(0), 4, ("order", "after", "has"))


class TestPromotion(unittest.TestCase):
    def test_two_good_days_raise_level(self):
        life = Life(9)
        for g in (True, False, True, True):
            life._advance(g)
        self.assertEqual((life.level, life.streak), (2, 0))
        life.level = len(C.LEVELS)
        for _ in range(5):
            life._advance(True)
        self.assertEqual(life.level, len(C.LEVELS))           # выше плана не растёт

    def test_real_day_and_verbs(self):
        life = Life(3)
        life.level = 4                            # со словами-событиями
        d = life.live_day(steps=1500)
        self.assertEqual(d["level"], 4)
        self.assertIn("поел", life.vocab(4).values())
        self.assertGreater(sum(life.lex.co[w]["ate"] for w in life.lex.heard), 0)
        again = Life.from_json(life.to_json())
        self.assertEqual(again.level, life.level)
        env, _, agent = again._world(again.today)
        obs = W.live_heard(agent, env, 1500, Lexicon(), again.vocab(4), random.Random(0))
        self.assertEqual(again.mind().obs["pos"], obs["pos"])     # день повторяется точно


if __name__ == "__main__":
    unittest.main()
