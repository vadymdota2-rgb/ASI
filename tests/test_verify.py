"""Шаг 4.26: удивление — проверить перемену, а не стирать знание сразу."""

import unittest

from asi.agents.hypotheses import VERIFY_WINDOW, Passability

KEY = 4


def model(verify, humble=False):
    clock = [0]
    pt = Passability(surprise=0.1, verify=verify, clock=lambda: clock[0], humble=humble)
    pt.add_item(KEY)

    def attempt(inv, moved):
        clock[0] += 1
        pt.learn(frozenset(inv), moved, {"t": clock[0], "last": {}, "tries": 0})
    return pt, attempt


def teach(attempt, n=40):
    for i in range(n):                           # с ключом пускает, без — нет
        attempt({KEY} if i % 2 else set(), bool(i % 2))


class TestVerify(unittest.TestCase):
    def test_fluke_keeps_knowledge(self):
        """Одна неудача с ключом (ошибка прогноза) при verify — знание остаётся."""
        pt, attempt = model(1.0)
        teach(attempt)
        attempt({KEY}, False)                    # удивление
        self.assertEqual(pt.resets, 1)
        self.assertIsNotNone(pt.rival)
        self.assertEqual(len(pt.hist), 41)       # ничего не стёрто
        for i in range(VERIFY_WINDOW):          # дальше мир прежний
            attempt({KEY} if i % 2 else set(), bool(i % 2))
        self.assertIsNone(pt.rival)              # новичок проиграл и исчез
        self.assertEqual(len(pt.hist), 41 + VERIFY_WINDOW)
        self.assertGreater(pt.predict(frozenset({KEY}))[0], 0.9)

    def test_old_behaviour_wipes(self):
        """Без verify — как раньше: удивление стирает опыт сразу."""
        pt, attempt = model(0.0)
        teach(attempt)
        attempt({KEY}, False)
        self.assertEqual(len(pt.hist), 1)
        self.assertIsNone(pt.rival)

    def test_real_change_wins(self):
        """Мир правда изменился (ключ больше не нужен — пускает всегда): новичок побеждает."""
        pt, attempt = model(1.0)
        teach(attempt)
        attempt(set(), True)                     # удивление: без ключа пустило
        self.assertIsNotNone(pt.rival)
        for _ in range(VERIFY_WINDOW):
            attempt(set(), True)
            if pt.rival is None:
                break
        self.assertIsNone(pt.rival)
        self.assertLess(len(pt.hist), VERIFY_WINDOW)     # старый опыт стёрт
        self.assertGreater(pt.predict(frozenset())[0], 0.5)


class TestHumble(unittest.TestCase):
    """Шаг 4.45: порог перемены — verify нат на каждую часть правила, в которое верю."""

    def test_size(self):
        pt, attempt = model(1.0, humble=True)
        teach(attempt)
        self.assertEqual(pt.best(), KEY)
        self.assertEqual(pt.size(), 1)                  # «ключ» — одна часть
        long = ("all", ((KEY, 1, 1), (("t", 4), 0, 1), (("since", KEY, 8), 0, 3)))
        pt.hyps[long] = dict(pt._fresh(), loss=-100.0)
        self.assertEqual(pt.size(), 3)
        pt.hyps[("and", long, ("t", 2))] = dict(pt._fresh(), loss=-200.0)
        self.assertEqual(pt.size(), 4)                  # склейка «И» раскрывается
        plain, _ = model(1.0)
        plain.hyps[long] = dict(plain._fresh(), loss=-100.0)
        self.assertEqual(plain.size(), 1)               # без скромности — как раньше

    def test_simple_change_still_fast(self):
        """Правило из одной части меняется так же быстро, как без скромности."""
        got = []
        for humble in (False, True):
            pt, attempt = model(1.0, humble)
            teach(attempt)
            attempt(set(), True)
            n = 0
            while pt.rival is not None and n < VERIFY_WINDOW:
                attempt(set(), True)
                n += 1
            got.append((n, len(pt.hist)))
        self.assertEqual(got[0], got[1])


if __name__ == "__main__":
    unittest.main()
