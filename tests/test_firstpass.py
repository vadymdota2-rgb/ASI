"""Шаг 4.47: до первого прохода через дверь счёт нажатий у агента — лишь нижняя граница
(считал не с рождения, а с тех пор, как увидел дверь), и чётность в ритуале по такому
проходу не судится. Иначе одна неточная запись навсегда убирала из ритуала «нечётное число
раз», а с ней — и фазу цикла, которую чётность маскировала (шаг 4.46)."""

import unittest

from asi.agents.grid import BUTTON
from asi.agents.hypotheses import Passability

ME = 20
ODD = ("prog", ("n", BUTTON), ("mod", 2))


def door(firstpass):
    p = Passability(periods=16, events=True, compose=True, grammar=True, ritual=True,
                    firstpass=firstpass)
    p.timed = True
    p.marks.add(BUTTON)
    return p


def first(p, presses):
    # первый проход: моего прохода ещё не было — счёт от того, как увидел дверь
    p.learn(frozenset(), True, {"t": 50, "last": {BUTTON: 45}, "tries": 0, "me": ME,
                                "counts": {BUTTON: presses}})


def live(p):
    first(p, 2)                                  # нажимал и до того, как увидел: записано 2
    for i in range(1, 6):                        # дальше — точный счёт: всегда нечётно
        t = 100 * i
        p.learn(frozenset(), True, {"t": t, "last": {BUTTON: t - 5, ME: t - 100}, "tries": 0,
                                    "me": ME, "counts": {BUTTON: 2 * i - 1}})
    return {a for a, lo, hi in p.rite[1]}


class TestFirstPass(unittest.TestCase):
    def test_parity_kept(self):
        self.assertIn(ODD, live(door(True)))

    def test_parity_lost_without(self):
        self.assertNotIn(ODD, live(door(False)))

    def test_first_pass_alone_still_judged(self):
        """Пока других проходов нет, судит и первый — как раньше."""
        p = door(True)
        first(p, 1)
        self.assertIn(ODD, {a for a, lo, hi in p.rite[1]})
        p = door(True)
        first(p, 2)
        self.assertNotIn(ODD, {a for a, lo, hi in p.rite[1]})


if __name__ == "__main__":
    unittest.main()
