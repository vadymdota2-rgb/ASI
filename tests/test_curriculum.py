"""Учебный план (шаг 4.36): мир растёт с агентом, уровни честно собираются."""

import random
import unittest

from asi import curriculum as C
from asi import exam
from asi import words as W
from asi.agents.grid import BUTTON, EMPTY, FOOD, KEY3, RIDDLE, RIDDLE2, STAY
from asi.agents.words import Lexicon
from asi.life import Life


class TestLevels(unittest.TestCase):
    def test_worlds_follow_level(self):
        for level in range(1, len(C.LEVELS) + 2):
            k, kinds, n, _, green = C.spec(level)
            for s in range(10):
                env, rule = C.world(100 + s, level)
                if C.disjunctive(level):              # «ИЛИ» (шаг 4.67): по k частей у пути
                    self.assertEqual(len(rule), 1)
                    self.assertEqual([len(b) for b in rule[0][1:]], [k, k])
                    rule = exam.flat(rule)
                    self.assertNotIn("has", [q[0] for q in rule])
                else:
                    self.assertEqual(len(rule), k)
                self.assertTrue(all(exam.part_kind(q) in kinds for q in rule))
                self.assertEqual(env.n, n)
                self.assertTrue(any(RIDDLE in row for row in env.grid))
                if green:
                    self.assertTrue(any(KEY3 in row for row in env.grid))
        self.assertIn("4 части", C.describe(8))
        self.assertIn("7 частей", C.describe(13))
        self.assertIn("две загадки подряд", C.describe(14))
        self.assertIn("правило меняется", C.describe(16))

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


class TestOr(unittest.TestCase):
    """Правило «ИЛИ» (шаг 4.67): два пути, каждый нужен."""

    def test_or_rule(self):
        from asi.agents.grid import BUTTON, BUTTON2, GridEnv
        q = ("or", (("order", BUTTON),), (("order", BUTTON2), ("count", BUTTON2, 2)))
        d = C._Door(10, {RIDDLE: 0, BUTTON: 5}, {BUTTON: 1}, set())
        self.assertTrue(d._holds(q))              # первый путь
        d = C._Door(10, {RIDDLE: 0, BUTTON2: 5}, {BUTTON2: 1}, set())
        self.assertFalse(d._holds(q))             # второй — не до конца
        d = C._Door(10, {RIDDLE: 0, BUTTON2: 5}, {BUTTON2: 2}, set())
        self.assertTrue(d._holds(q))
        self.assertFalse(d._holds(("not", q)))
        self.assertEqual(exam._marks(q), {BUTTON, BUTTON2})
        self.assertEqual(len(exam.flat([q])), 3)
        self.assertIn(" ИЛИ ", exam.rule_text([q]))
        self.assertIsNotNone(GridEnv)

    def test_both_ways_needed(self):
        for s in range(20):
            env, rule = C.world(500 + s, 17)
            a, b = rule[0][1:]
            self.assertFalse(set(a) & set(b))
            self.assertTrue(C.feasible([*a, ("not", ("or", b))]))
            self.assertTrue(C.feasible([*b, ("not", ("or", a))]))
            for m in exam._marks(rule[0]):        # кнопки обоих путей — на карте
                self.assertTrue(any(m in row for row in env.grid))
        self.assertIn("ИЛИ", C.describe(17))


class TestNewLaws(unittest.TestCase):
    """Новые виды законов (шаг 4.44): дверь за дверью и смена правила."""

    def test_door_after_door(self):
        for s in range(10):
            env, rule = C.world(400 + s, 14)
            mid, m2 = env.n // 2, env.n // 2 + (env.n - env.n // 2) // 2
            self.assertTrue(C.feasible(env.riddle2))
            self.assertEqual(sum(row.count(RIDDLE2) for row in env.grid), 1)
            self.assertTrue(all(env.grid[i][m2] in (1, RIDDLE2) for i in range(env.n)))  # стена
            on_map = {c for row in env.grid for c in row}
            for q in rule + env.riddle2:          # всё, о чём говорят правила, — на карте
                need = [q[1]] if q[0] == "has" else exam._marks(q)
                self.assertTrue(set(need) <= on_map, (s, q))
            food = [j for row in env.grid for j, c in enumerate(row) if c == FOOD]
            self.assertTrue(food and all(j > m2 for j in food))   # еда — за второй дверью
            self.assertLess(env.pos[1], mid)

    def test_buttons_on_both_sides(self):
        """Кнопки каждого правила — по обе стороны его двери: где бы ни оказался агент, правило
        выполнимо (иначе за дверью он заперт — так было в первой версии смены правила)."""
        for level in (14, 15, 16):
            for s in range(8):
                env, rule = C.world(410 + s, level)
                pairs = [(rule, RIDDLE)]
                if env.riddle2 is not None:
                    pairs.append((env.riddle2, RIDDLE2))
                if env.next_rule is not None:
                    pairs.append((env.next_rule, RIDDLE))
                for r, door in pairs:
                    row, col = next((i, j) for i, x in enumerate(env.grid) for j, c in enumerate(x) if c == door)
                    for side in (-1, 1):
                        here = {env.grid[i][j] for i, j in C._region(env, (row, col + side))}
                        for q in r:
                            self.assertTrue(exam._marks(q) <= here, (level, s, door, side, q))

    def test_timed_rules_doable_from_each_side(self):
        """Шаг 4.51: правило с частями во времени выполнимо с каждой стороны своей двери по
        настоящей карте (кнопки не только есть в зоне, но и успеть их нажать). Раньше кнопка
        того же типа, поставленная другой дверью далеко, мешала поставить свою у двери, и в
        23 из 80 миров уровня 15 вторая дверь со стороны подхода не открывалась ничем."""
        for level in (14, 15):
            for s in range(200, 216):
                env, rule = C.world(s, level)
                for r, door in ((rule, RIDDLE), (env.riddle2, RIDDLE2)):
                    if r is None or not any(q[0] in ("within", "gap") for q in r):
                        continue
                    row, col = next((i, j) for i, x in enumerate(env.grid) for j, c in enumerate(x) if c == door)
                    for side in (-1, 1):
                        start = (row, col + side)
                        self.assertTrue(C._doable(env, r, door, start, C._steps(env, start)), (level, s, door, side))

    def test_doable_sees_distance(self):
        """_doable судит по шагам: «X не дальше 3 шагов назад» с кнопкой в 6 шагах невыполнимо."""
        env, _ = C.world(401, 14)
        i, j = next((i, j) for i, row in enumerate(env.grid) for j, c in enumerate(row) if c == RIDDLE)
        for a in range(env.n):
            for b in range(env.n):
                if env.grid[a][b] == BUTTON:
                    env.grid[a][b] = EMPTY
        start = (i, j - 1)
        steps = C._steps(env, start)
        far = max((c for c in steps if env.grid[c[0]][c[1]] == EMPTY), key=lambda c: steps[c])
        env.grid[far[0]][far[1]] = BUTTON
        self.assertFalse(C._doable(env, [("within", BUTTON, 3)], RIDDLE, start, C._steps(env, start)))
        self.assertTrue(C._doable(env, [("within", BUTTON, 2 * steps[far] + 2)], RIDDLE, start, C._steps(env, start)))

    def test_each_riddle_counts_its_own(self):
        """«После моего прохода» и счёт нажатий — свои у каждой загадки."""
        env, _ = C.world(401, 14)
        env.riddle, env.riddle2 = [("count", BUTTON, 1)], [("count", BUTTON, 1)]
        env.presses[BUTTON] = env.presses2[BUTTON] = 1
        env.last_type = {BUTTON: 5, RIDDLE: 7, RIDDLE2: 3}
        env.t = 8
        self.assertTrue(env._holds(("order", BUTTON), RIDDLE2))
        self.assertFalse(env._holds(("order", BUTTON), RIDDLE))
        i, j = next((i, j) for i, row in enumerate(env.grid) for j, c in enumerate(row) if c == RIDDLE)
        env.pos = (i, j - 1)
        env.step(3)                               # вправо — в первую загадку
        self.assertEqual(env.pos, (i, j))
        self.assertEqual((env.presses[BUTTON], env.presses2[BUTTON]), (0, 1))

    def test_rule_changes(self):
        env, rule = C.world(402, 16)
        self.assertEqual(env.change_at, C.CHANGE_AT)
        self.assertNotEqual(env.next_rule, rule)
        self.assertTrue(C.feasible(env.next_rule))
        self.assertIn("с шага", C.rule_text(env, rule))
        env.t = C.CHANGE_AT - 1
        self.assertEqual(env.riddle, rule)
        env.step(STAY)
        self.assertEqual(env.riddle, env.next_rule)

    def test_grasp_needs_both(self):
        env, _ = C.world(403, 14)
        _, seen = exam.grasp_watch(None, env, 100)
        self.assertEqual(set(seen.doors), {RIDDLE, RIDDLE2})
        seen.doors[RIDDLE][:] = [20, 20, 10]
        self.assertFalse(exam.grasped(seen))
        seen.doors[RIDDLE2][:] = [20, 19, 6]
        self.assertTrue(exam.grasped(seen))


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
