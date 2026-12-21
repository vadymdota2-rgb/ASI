"""Шаг 4.29: перепроверка — опыт стареет, если скрытые правила здесь меняются."""

import math
import unittest

from asi.agents.hypotheses import Passability
from asi.agents.revisit import RT_PRIOR, Revisit

KEY, DOOR = 4, 5


class TestRetest(unittest.TestCase):
    def test_no_changes_no_retest(self):
        """Мир не менялся (λ = 0) — перепроверка ничего не обещает."""
        r = Revisit(100, retest=True)
        r.attempt(DOOR, frozenset({KEY}), True, 100, 0)
        r.attempt(DOOR, frozenset(), False, 101, 0)
        self.assertEqual(r.bits(DOOR, frozenset({KEY}), 500), 0.0)

    def test_old_experience_worth_retesting(self):
        """Перемены были — старый опыт обещает больше бит, чем свежий; непробованное
        и «всегда закрыто» (стена) — нет: это дело других частей любопытства."""
        r, now = Revisit(100, retest=True), 1000
        r.attempt(DOOR, frozenset(), False, 600, 0)
        r.attempt(1, frozenset(), False, 700, 0)                      # стена: всегда закрыто
        r.attempt(DOOR, frozenset({KEY}), True, now - 10, 3)          # подтвердила 3 перемены
        self.assertAlmostEqual(r.hazard, 3 / (now - 10 + RT_PRIOR))
        fresh, old = r.bits(DOOR, frozenset({KEY}), now), r.bits(DOOR, frozenset(), now)
        self.assertLess(fresh, old)
        self.assertAlmostEqual(old, 1 - math.exp(-r.hazard * 400))
        self.assertEqual(r.bits(DOOR, frozenset({6}), now), 0.0)      # не пробовал
        self.assertEqual(r.bits(1, frozenset(), now), 0.0)            # стена

    def test_change_counted_only_when_confirmed(self):
        """Перемена — когда новичок победил старое знание, а не первое знакомство."""
        clock = [0]
        pt = Passability(surprise=0.1, verify=1.0, clock=lambda: clock[0])
        pt.add_item(KEY)

        def attempt(inv, moved):
            clock[0] += 1
            pt.learn(frozenset(inv), moved, {"t": clock[0], "last": {}, "tries": 0})
        for i in range(40):                      # с ключом пускает, без — нет
            attempt({KEY} if i % 2 else set(), bool(i % 2))
        self.assertEqual(pt.changes, 0)
        for i in range(10):                      # теперь наоборот: правило сменилось
            attempt({KEY} if i % 2 else set(), not i % 2)
        self.assertEqual(pt.changes, 1)


if __name__ == "__main__":
    unittest.main()
