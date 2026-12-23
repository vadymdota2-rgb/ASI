"""Счёт «X после моего прохода» (asi/agents/causal.py: Since). С from_start (шаг 4.40)
до первого прохода через Y счёт идёт с начала жизни — так считает и мир с загадкой, даже
если Y агент ещё не видел. Без него — с того шага, как Y попал в поле зрения."""

import unittest

from asi.agents.causal import Since


class TestSince(unittest.TestCase):
    def test_before_first_pass(self):
        s = Since(from_start=True)
        for t in (11, 0, 11, 19):                 # кнопка дважды, третья — дверь 20 не видел
            s.step(t, ())
        self.assertEqual(s[20], {11: 2, 0: 1, 19: 1})

    def test_reset_on_pass(self):
        s = Since(from_start=True)
        for t in (11, 20, 11):                    # прошёл дверь 20: её счёт с нуля
            s.step(t, ())
        self.assertEqual(s[20], {11: 1})
        self.assertEqual(s[11], {})               # на кнопку только что вступил: с нуля
        self.assertEqual(s[5], {11: 2, 20: 1})    # дверь 5 не проходил: с начала

    def test_only_seen(self):
        """Без from_start считаются только виденные типы: дверь 20 увидел после кнопки."""
        s = Since()
        s.step(11, {0, 11})
        s.step(0, {0, 11, 20})
        self.assertEqual(s[20], {0: 1})


if __name__ == "__main__":
    unittest.main()
