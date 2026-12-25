"""Ревизия 4.49: ответ _contradiction помнится, пока история та же, — и меняется вместе с ней."""

import unittest

from asi.agents.hypotheses import Passability

A, B = frozenset({1}), frozenset({2})


def rec(inv, moved):
    return (inv, moved, {"t": 0, "last": {}, "tries": 0})


class TestContradiction(unittest.TestCase):
    def test_tracks_history(self):
        p = Passability()
        self.assertFalse(p._contradiction())
        p.hist.append(rec(A, True))
        self.assertFalse(p._contradiction())
        p.hist.append(rec(A, False))                 # растёт с конца
        self.assertTrue(p._contradiction())
        self.assertTrue(p._contradiction())          # из памяти
        p.hist.pop(0)                                # теряет начало
        self.assertFalse(p._contradiction())
        p.hist.append(rec(B, True))
        p.hist.pop(0)                                # та же длина, другие записи
        self.assertFalse(p._contradiction())
        p.hist.clear()
        p.hist += [rec(B, True), rec(B, False)]       # очищена и снова та же длина
        self.assertTrue(p._contradiction())
        p.hist = [rec(B, True)]                      # новый список
        self.assertFalse(p._contradiction())


class TestContradictionRandom(unittest.TestCase):
    def test_matches_full_scan(self):
        """Тысячи случайных правок истории (как в learn: в конец, с начала, сброс) — ответ
        с приращением тот же, что полный просмотр."""
        import random
        rng = random.Random(0)
        p = Passability()
        for _ in range(20000):
            r = rng.random()
            if r < 0.02:
                p.hist.clear()
            elif r < 0.03:
                p.hist = []
            else:
                p.hist.append(rec(frozenset({rng.randrange(4)}), rng.random() < 0.5))
                if len(p.hist) > 30:
                    p.hist.pop(0)
            if rng.random() < 0.6:
                continue                             # и между вызовами — по нескольку правок
            seen, full = {}, False
            for inv, moved, _ in p.hist:
                if seen.setdefault(inv, moved) != moved:
                    full = True
            self.assertEqual(p._contradiction(), full)


if __name__ == "__main__":
    unittest.main()
