"""Шаг 4.46: фаза ритуала по самим проходам, когда другая недостающая часть мешает."""

import random
import unittest

from asi.agents.hypotheses import Passability


def model(tolerant, passes, fails):
    pt = Passability(periods=8, tolerant=tolerant)
    for t in passes:
        pt.hist.append((frozenset(), True, {"t": t, "last": {}, "tries": 0}))
    for t in fails:
        pt.hist.append((frozenset(), False, {"t": t, "last": {}, "tries": 0}))
    pos = [(inv, ctx) for inv, moved, ctx in pt.hist if moved]
    return pt._missing_phase(pos, [])


class TestTolerant(unittest.TestCase):
    # проходы только в фазах 1..3 цикла 8; отказы — во всех фазах: часть из них — от
    # другой недостающей части (чётности), они попадают и в фазы проходов
    passes = [8 * k + 1 + random.Random(k).randrange(3) for k in range(20)]
    fails = random.Random(0).sample(sorted(set(range(400)) - set(passes)), 120)

    def test_strict_misses_masked_phase(self):
        self.assertIsNone(model(False, self.passes, self.fails))

    def test_tolerant_finds_it(self):
        self.assertEqual(model(True, self.passes, self.fails), (("t", 8), 1, 3))

    def test_no_phase_no_part(self):
        """Проходы в случайных фазах — фазы нет, и терпимость её не выдумывает."""
        rng = random.Random(1)
        passes = rng.sample(range(400), 20)
        self.assertIsNone(model(True, passes, self.fails))

    def test_few_passes(self):
        self.assertIsNone(model(True, self.passes[:5], self.fails))


if __name__ == "__main__":
    unittest.main()
