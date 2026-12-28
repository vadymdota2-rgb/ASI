"""Шаг 4.61: тревога — накопленное лишнее удивление прогноза (CUSUM) рождает новичка."""

import unittest

from asi.agents.hypotheses import Passability

KEY = 4


def model(alarm):
    clock = [0]
    pt = Passability(surprise=0.001, verify=1.0, clock=lambda: clock[0], alarm=alarm)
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


if __name__ == "__main__":
    unittest.main()
