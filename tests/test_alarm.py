"""Шаг 4.61: тревога — накопленное лишнее удивление прогноза (CUSUM) рождает новичка.
Шаг 4.62: суд новичка — окно (window) и перевес по последним попыткам (judge)."""

import unittest

from asi.agents.hypotheses import Passability

KEY = 4


def model(alarm, **kw):
    clock = [0]
    pt = Passability(surprise=0.001, verify=1.0, clock=lambda: clock[0], alarm=alarm, **kw)
    pt.add_item(KEY)

    def attempt(inv, moved):
        clock[0] += 1
        pt.learn(frozenset(inv), moved, {"t": clock[0], "last": {}, "tries": 0})
    return pt, attempt


def teach(attempt, n=40):
    for i in range(n):                           # с ключом пускает, без — нет
        attempt({KEY} if i % 2 else set(), bool(i % 2))


class TestAlarm(unittest.TestCase):
    def test_quiet_world(self):
        """Мир прежний: прогноз верен, сумма не растёт — тревоги нет."""
        pt, attempt = model(4.0)
        teach(attempt, 200)
        self.assertIsNone(pt.rival)
        self.assertEqual(pt.resets, 0)

    def test_change_raises_alarm(self):
        """Ключ больше не нужен: без тревоги (удивление почти выключено) новичок не рождается,
        с тревогой — после нескольких уверенных ошибок рождается и побеждает."""
        for alarm, born in ((0.0, False), (4.0, True)):
            pt, attempt = model(alarm)
            teach(attempt)
            seen = False
            for _ in range(30):
                attempt(set(), True)
                seen = seen or pt.rival is not None
            self.assertEqual(seen, born)
            self.assertEqual(pt.resets > 0, born)
        self.assertGreater(pt.changes, 0)        # с тревогой перемена принята
        self.assertGreater(pt.predict(frozenset())[0], 0.5)

    def test_newcomer_has_no_alarm(self):
        pt, attempt = model(4.0)
        teach(attempt)
        self.assertEqual(pt._newcomer()["model"].alarm, 0.0)
        self.assertEqual(pt.alarm, 4.0)


class TestJudge(unittest.TestCase):
    def fluke(self, **kw):
        """Мир прежний, одна случайность: сколько попыток живёт новичок."""
        clock = [0]
        pt = Passability(surprise=0.1, verify=1.0, clock=lambda: clock[0], **kw)
        pt.add_item(KEY)

        def attempt(inv, moved):
            clock[0] += 1
            pt.learn(frozenset(inv), moved, {"t": clock[0], "last": {}, "tries": 0})
        teach(attempt)
        attempt({KEY}, False)
        self.assertIsNotNone(pt.rival)
        n = 0
        while pt.rival is not None and n < 500:
            attempt({KEY} if n % 2 else set(), bool(n % 2))
            n += 1
        self.assertEqual(pt.changes, 0)          # знание осталось
        return n

    def test_window(self):
        self.assertEqual(self.fluke(), 20)
        self.assertEqual(self.fluke(window=60), 60)
        self.assertEqual(self.fluke(window=60, judge=10), 60)

    def test_recent_lead(self):
        """Перемена: суд по последним попыткам принимает её не позже суда по всем."""
        when = {}
        for judge in (0, 10):
            pt, attempt = model(4.0, window=60, judge=judge)
            teach(attempt)
            for i in range(60):
                attempt(set(), True)
                if pt.changes:
                    when[judge] = i
                    break
        self.assertIn(10, when)
        self.assertLessEqual(when[10], when.get(0, 10**9))


if __name__ == "__main__":
    unittest.main()
