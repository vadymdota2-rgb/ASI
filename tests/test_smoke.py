"""Быстрые проверки: каждый мир выдаёт допустимые символы, каждый разум
выдаёт корректное распределение и учится на простом мире лучше случайного."""

import itertools
import random
import unittest

import numpy as np

from asi.bench import run
from asi.learners import LEARNERS
from asi.worlds import V, WORLDS


class TestWorlds(unittest.TestCase):
    def test_symbols_in_range(self):
        for name, (fn, _, _) in WORLDS.items():
            for s in itertools.islice(fn(random.Random(0)), 500):
                self.assertTrue(0 <= s < V, name)


class TestLearners(unittest.TestCase):
    def test_distribution(self):
        for key, cls in LEARNERS.items():
            l = cls()
            for s in itertools.islice(WORLDS["шум"][0](random.Random(0)), 50):
                p = l.predict()
                self.assertEqual(p.shape, (V,), key)
                self.assertAlmostEqual(float(p.sum()), 1.0, places=5, msg=key)
                self.assertTrue((p >= 0).all(), key)
                l.update(s)

    def test_learns_cycle(self):
        for key, cls in LEARNERS.items():
            if key == "uniform":
                continue
            correct, _ = run(cls(), WORLDS["цикл"][0], 0, 400)
            self.assertGreater(np.mean(correct[-100:]), 0.9, key)


class TestTelegram(unittest.TestCase):
    def test_chunks_split_by_lines(self):
        from bot.telegram_bot import chunks
        text = "".join(f"строка {i} <&>\n" for i in range(2000))
        parts = chunks(text)
        self.assertEqual("".join(parts), text)
        self.assertTrue(all(len(x) <= 3800 for x in parts))
        self.assertTrue(all(x.endswith("\n") for x in parts))


if __name__ == "__main__":
    unittest.main()
