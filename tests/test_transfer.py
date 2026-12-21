"""Экзамен на перенос: семьи миров — одна форма правила, кнопки свои."""

import random
import unittest

from asi import exam, transfer


class TestTransfer(unittest.TestCase):
    def test_family_keeps_form(self):
        for base in range(3000, 3020):
            r0 = transfer.family_rule(base, 0)
            self.assertEqual(r0, exam.world(base)[1])                  # первый мир — как на экзамене
            for k in range(1, 4):
                rk = transfer.family_rule(base, k)
                self.assertEqual([exam.part_kind(q) for q in rk], [exam.part_kind(q) for q in r0])
                self.assertEqual(transfer.family_rule(base, k), rk)     # воспроизводимо

    def test_remap_is_permutation(self):
        rule = [("after", exam.MARKS[0], exam.MARKS[1]), ("has", exam.KEYS[0]), ("phase", 8, 4),
                ("gap", exam.MARKS[1], exam.MARKS[2], 10), ("not", ("order", exam.MARKS[2]))]
        out = transfer.remap(rule, random.Random(3))
        self.assertEqual(out[2], ("phase", 8, 4))
        self.assertEqual(out[3][3], 10)
        self.assertIn(out[1][1], exam.KEYS)
        self.assertEqual(len({out[0][1], out[0][2]}), 2)
        self.assertEqual(out[4][0], "not")

    def test_world_rule_override(self):
        """Своё правило не меняет остальной мир (карта, кнопки — как у засева)."""
        e1, _ = exam.world(7, rule=exam.world(7)[1])
        e2, _ = exam.world(7)
        self.assertEqual(e1.grid, e2.grid)
        self.assertEqual(e1.riddle, e2.riddle)


if __name__ == "__main__":
    unittest.main()
