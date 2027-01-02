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


    def test_heldout_sets(self):
        """Отложенные наборы 6.2–6.8: виды по кругу, правило с кнопками на карте, текст есть."""
        for laws in (general.HELDOUT, general.HELDOUT63, general.HELDOUT64, general.HELDOUT65,
                     general.HELDOUT66, general.HELDOUT67, general.HELDOUT68, general.HELDOUT69, general.HELDOUT610):
            kinds = Counter()
            for s in range(8000, 8008):
                kind, new, ctrl = general.rules(s, laws)
                kinds[kind] += 1
                env = general.world(s, new)
                on_map = {c for row in env.grid for c in row}
                self.assertTrue({m for q in new for m in exam._marks(q)} <= on_map)
                self.assertNotIn("None", exam.rule_text(new))
            self.assertEqual(set(kinds), set(laws))

    def test_heldout64_parts(self):
        """Законы шага 6.4: на одну больше, поровну по 2, X + Y = Z + 1, почти поровну."""
        e = GridEnv(0, 8)
        e.presses = Counter({BUTTON: 3, BUTTON2: 2})
        self.assertTrue(e._holds(("onemore", BUTTON, BUTTON2)))
        self.assertFalse(e._holds(("onemore", BUTTON2, BUTTON)))
        self.assertFalse(e._holds(("pair2", BUTTON, BUTTON2)))
        self.assertTrue(e._holds(("within1", BUTTON, BUTTON2)))
        self.assertFalse(e._holds(("balance", BUTTON, BUTTON2, BUTTON3)))
        e.presses[BUTTON3] = 4
        self.assertTrue(e._holds(("balance", BUTTON, BUTTON2, BUTTON3)))
        e.presses[BUTTON] = 2
        self.assertTrue(e._holds(("pair2", BUTTON, BUTTON2)))
        e.presses[BUTTON] = 0
        self.assertFalse(e._holds(("within1", BUTTON, BUTTON2)))     # обе хоть раз


    def test_heldout67_parts(self):
        """Законы шага 6.7: X = Y + 3, X = Y + Z + 1, 2·X = Y + 2, X = Y и Z = Y + 1."""
        e = GridEnv(0, 8)
        e.presses = Counter({BUTTON: 4, BUTTON2: 1, BUTTON3: 2})
        self.assertTrue(e._holds(("diff3", BUTTON, BUTTON2)))
        self.assertTrue(e._holds(("trisum", BUTTON, BUTTON2, BUTTON3)))
        self.assertFalse(e._holds(("twomore", BUTTON, BUTTON2)))          # 8 ≠ 3
        self.assertFalse(e._holds(("twomore", BUTTON3, BUTTON)))          # 4 ≠ 6
        self.assertFalse(e._holds(("eqthree", BUTTON, BUTTON2, BUTTON3)))
        e.presses = Counter({BUTTON: 2, BUTTON2: 2, BUTTON3: 3})
        self.assertTrue(e._holds(("eqthree", BUTTON, BUTTON2, BUTTON3)))
        self.assertTrue(e._holds(("twomore", BUTTON, BUTTON2)))           # 4 = 2 + 2
        e.presses = Counter({BUTTON: 3})
        self.assertFalse(e._holds(("diff3", BUTTON, BUTTON2)))             # Y хоть раз


    def test_heldout68_parts(self):
        """Законы шага 6.8: X = Y + 4, X + Y = Z + 3, X = Y и Z = X + 3, 2·X = Y + 3."""
        e = GridEnv(0, 8)
        e.presses = Counter({BUTTON: 5, BUTTON2: 1, BUTTON3: 3})
        self.assertTrue(e._holds(("diff4", BUTTON, BUTTON2)))
        self.assertTrue(e._holds(("sumz", BUTTON, BUTTON2, BUTTON3)))
        self.assertTrue(e._holds(("dbl2", BUTTON3, BUTTON3)))             # 6 = 3 + 3
        self.assertFalse(e._holds(("dbl2", BUTTON2, BUTTON2)))            # 2 ≠ 4
        e.presses = Counter({BUTTON: 2, BUTTON2: 2, BUTTON3: 5})
        self.assertTrue(e._holds(("twoeq", BUTTON, BUTTON2, BUTTON3)))
        self.assertFalse(e._holds(("diff4", BUTTON3, BUTTON3)))

    def test_heldout69_parts(self):
        """Законы шага 6.9: X = Y + 5, X + Y = Z + 4, 2·X = Y + 4, X = Y и Z = X + 4."""
        e = GridEnv(0, 8)
        e.presses = Counter({BUTTON: 6, BUTTON2: 1, BUTTON3: 3})
        self.assertTrue(e._holds(("diff5", BUTTON, BUTTON2)))
        self.assertTrue(e._holds(("sumy4", BUTTON, BUTTON2, BUTTON3)))    # 6 + 1 = 3 + 4
        self.assertFalse(e._holds(("dbl4", BUTTON3, BUTTON2)))            # 6 ≠ 5
        e.presses = Counter({BUTTON: 3, BUTTON2: 2, BUTTON3: 7})
        self.assertTrue(e._holds(("dbl4", BUTTON, BUTTON2)))              # 6 = 2 + 4
        self.assertFalse(e._holds(("diff5", BUTTON3, BUTTON3)))
        e.presses = Counter({BUTTON: 2, BUTTON2: 2, BUTTON3: 6})
        self.assertTrue(e._holds(("twoeq4", BUTTON, BUTTON2, BUTTON3)))
        self.assertFalse(e._holds(("twoeq4", BUTTON, BUTTON3, BUTTON2)))

    def test_heldout610_parts(self):
        """Законы шага 6.10 — пары равенств: X = Y + 1 и Z = Y + 3; Y = 2·X и Z = X + 1;
        X = Y и Z = 2·X; X = Y + 2 и Z = X + 2."""
        e = GridEnv(0, 8)
        e.presses = Counter({BUTTON: 3, BUTTON2: 2, BUTTON3: 5})
        self.assertTrue(e._holds(("pair13", BUTTON, BUTTON2, BUTTON3)))
        self.assertFalse(e._holds(("pair13", BUTTON3, BUTTON2, BUTTON)))
        e.presses = Counter({BUTTON: 2, BUTTON2: 4, BUTTON3: 3})
        self.assertTrue(e._holds(("dblinc", BUTTON, BUTTON2, BUTTON3)))
        self.assertFalse(e._holds(("dblinc", BUTTON, BUTTON3, BUTTON2)))
        e.presses = Counter({BUTTON: 2, BUTTON2: 2, BUTTON3: 4})
        self.assertTrue(e._holds(("eqtwo", BUTTON, BUTTON2, BUTTON3)))
        e.presses = Counter({BUTTON: 0, BUTTON2: 0, BUTTON3: 0})
        self.assertFalse(e._holds(("eqtwo", BUTTON, BUTTON2, BUTTON3)))   # X = Y ≥ 1
        e.presses = Counter({BUTTON: 3, BUTTON2: 1, BUTTON3: 5})
        self.assertTrue(e._holds(("gap22", BUTTON, BUTTON2, BUTTON3)))
        self.assertFalse(e._holds(("gap22", BUTTON3, BUTTON2, BUTTON)))


if __name__ == "__main__":
    unittest.main()
