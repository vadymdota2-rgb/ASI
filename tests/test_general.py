"""Шаг 6.1: законы вне языка агента — только в мире (asi/general.py)."""
import unittest
from collections import Counter

from asi import exam, general
from asi.agents.grid import BUTTON, BUTTON2, BUTTON3, RIDDLE, GridEnv


class TestGeneral(unittest.TestCase):
    def test_new_parts(self):
        """Новые законы мира: больше, сумма, разные кнопки, поровну — по счёту после прохода."""
        e = GridEnv(0, 8)
        e.presses = Counter({BUTTON: 2, BUTTON2: 1, 0: 9})      # пол не кнопка
        self.assertTrue(e._holds(("more", BUTTON, BUTTON2)))
        self.assertFalse(e._holds(("more", BUTTON2, BUTTON)))
        self.assertTrue(e._holds(("sum", BUTTON, BUTTON2, 3)))
        self.assertFalse(e._holds(("sum", BUTTON2, BUTTON3, 3)))
        self.assertTrue(e._holds(("distinct", 2)))
        self.assertFalse(e._holds(("distinct", 3)))
        self.assertFalse(e._holds(("same", BUTTON, BUTTON2)))
        e.presses[BUTTON2] = 2
        self.assertTrue(e._holds(("same", BUTTON, BUTTON2)))
        self.assertFalse(e._holds(("same", BUTTON3, BUTTON3 + 100)))   # поровну, но ни разу — нет

    def test_pairs(self):
        """Пара миров засева: новый закон и одна обычная часть; контроль — та же обычная часть
        и вторая обычная; виды по кругу; оба правила выполнимы и с кнопками на карте."""
        kinds = Counter()
        for s in range(4000, 4012):
            kind, new, ctrl = general.rules(s)
            self.assertEqual((kind, new, ctrl), general.rules(s))
            kinds[kind] += 1
            self.assertEqual(new[0], ctrl[0])
            self.assertEqual(new[1][0], kind)
            self.assertNotIn(exam.part_kind(ctrl[1]), general.NEW)
            env = general.world(s, new)
            self.assertEqual(env.riddle, new)
            on_map = {c for row in env.grid for c in row}
            self.assertTrue({m for q in new for m in exam._marks(q)} <= on_map)
            self.assertIn(RIDDLE, on_map)
            self.assertNotIn("нажата", exam.rule_text([("distinct", 2)]))
        self.assertEqual(set(kinds), set(general.NEW))


if __name__ == "__main__":
    unittest.main()
