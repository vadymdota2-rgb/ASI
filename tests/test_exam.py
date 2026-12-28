"""Экзамен на новых мирах: генератор правил и дверь-загадка."""

import random
import unittest

from asi import exam as X
from asi.agents.envs import BUTTON, BUTTON2, KEY, RIDDLE


def at_door(e):
    door = next((i, j) for i in range(e.n) for j in range(e.n) if e.grid[i][j] == RIDDLE)
    return door, (door[0], door[1] - 1)


class TestExam(unittest.TestCase):
    def test_grasp_watch_changes_nothing(self):
        """«Правило понято» смотрит на прогноз агента, но жизнь та же: еда — как без него."""
        import json
        from pathlib import Path
        from asi.agents.causal import CausalAgent
        from asi.arena import live
        cfg = json.loads((Path(X.__file__).parent / "agents/improved.json").read_text())["config"]
        _, _, food, _, _, ((tries, right, passes), know) = X._life((cfg, 1001, False, 800))
        r = live(CausalAgent(seed=1001, **cfg), X.world(1001)[0], 800)
        self.assertEqual(food, (r["early"] + r["late"]) / 2)
        self.assertTrue(0.0 <= know <= 1.0)          # знание без поведения (шаг 4.61)
        self.assertGreater(tries, 0)
        self.assertLessEqual(right, tries)
        self.assertLessEqual(passes, tries)

    def test_rules_have_no_repeated_kinds(self):
        rng = random.Random(0)
        for _ in range(500):
            rule = X.make_rule(rng)
            self.assertTrue(1 <= len(rule) <= 3)
            kinds = [X.part_kind(q) for q in rule]
            pairs = [frozenset(q[1][1:] if q[0] == "not" else q[1:]) for q in rule
                     if X.part_kind(q) in ("after", "notafter")]
            self.assertEqual(len(kinds), len(set(kinds)))
            self.assertLessEqual(len(pairs), 1)

    def test_world_is_deterministic_and_marks_present(self):
        for s in range(20):
            e1, r1 = X.world(s)
            e2, r2 = X.world(s)
            self.assertEqual(r1, r2)
            self.assertEqual(e1.grid, e2.grid)
            cells = {c for row in e1.grid for c in row}
            for q in r1:
                for m in X._marks(q):
                    self.assertIn(m, cells)
            self.assertEqual(X.world(s, open_door=True)[0].riddle, [])

    def test_riddle_rule_checked(self):
        e, _ = X.world(3)
        door, side = at_door(e)
        cases = [([("order", BUTTON)], {BUTTON: 5, RIDDLE: 2}, set(), True),
                 ([("order", BUTTON)], {BUTTON: 1, RIDDLE: 2}, set(), False),
                 ([("after", BUTTON2, BUTTON)], {BUTTON: 3, BUTTON2: 4}, set(), True),
                 ([("not", ("after", BUTTON2, BUTTON))], {BUTTON: 3, BUTTON2: 4}, set(), False),
                 ([("within", BUTTON, 5)], {BUTTON: 6}, set(), True),
                 ([("within", BUTTON, 3)], {BUTTON: 6}, set(), False),
                 ([("has", KEY), ("order", BUTTON)], {BUTTON: 5}, {KEY}, True),
                 ([("has", KEY), ("order", BUTTON)], {BUTTON: 5}, set(), False)]
        for rule, last, inv, ok in cases:
            e.pos, e.t, e.riddle, e.last_type, e.inv = side, 10, rule, dict(last), set(inv)
            e.step(3)
            self.assertEqual(e.pos == door, ok, (rule, last, inv))

    def test_count_resets_after_pass(self):
        e, _ = X.world(3)
        door, side = at_door(e)
        e.riddle, e.pos, e.t = [("count", BUTTON, 2)], side, 10
        e.presses[BUTTON] = 2
        e.step(3)
        self.assertEqual(e.pos, door)
        self.assertEqual(e.presses[BUTTON], 0)
        e.step(2)                                # назад к стене двери
        e.pos = side
        e.step(3)
        self.assertNotEqual(e.pos, door)

    def test_gap_and_toggle(self):
        """Промежуток «Y не позже N шагов после X» и переключатель «нечётное число нажатий»."""
        e, _ = X.world(3)
        door, side = at_door(e)
        for rule, last, presses, ok in (
                ([("gap", BUTTON, BUTTON2, 4)], {BUTTON: 3, BUTTON2: 6}, {}, True),
                ([("gap", BUTTON, BUTTON2, 4)], {BUTTON: 1, BUTTON2: 6}, {}, False),
                ([("gap", BUTTON, BUTTON2, 4)], {BUTTON: 6, BUTTON2: 3}, {}, False),
                ([("odd", BUTTON)], {}, {BUTTON: 3}, True),
                ([("odd", BUTTON)], {}, {BUTTON: 2}, False)):
            e.pos, e.t, e.riddle, e.last_type = side, 10, rule, dict(last)
            e.presses.clear()
            e.presses.update(presses)
            e.step(3)
            self.assertEqual(e.pos == door, ok, (rule, last, presses))

    def test_summary_by_part(self):
        out = X.summarize([{"parts": ["order", "has"], "understanding": 1.0, "harm": 0},
                           {"parts": ["order"], "understanding": 0.0, "harm": 0}])
        self.assertEqual(out["by_part"], {"has": 1.0, "order": 0.5})
        self.assertEqual(out["solved"], 1)


if __name__ == "__main__":
    unittest.main()
