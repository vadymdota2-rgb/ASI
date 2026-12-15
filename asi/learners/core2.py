"""Ядро v2: ядро v1 + поиск правил.

Ядро v1 запоминает. Ядро v2 вдобавок ищет правила: перебирает маленькие
программы на простом «языке» и проверяет, какая из них объясняет опыт.

Язык (врождённое «чувство числа» — сами правила НЕ заданы, только кирпичики):
  x, y, z, w — символы 1..8 шагов назад
  (x + y) % 10,  (x + y) // 10                    — разряд суммы и перенос
  (x + y + (z + w) // 10) % 10  и  … // 10         — сумма с переносом из младшего разряда

Всего ~1600 программ. Когда программа верна? Не всегда, а в определённый
момент: «через 1 шаг после символа '='». Поэтому для каждой программы и
каждого символа-ориентира A ядро считает, как часто программа права,
если с момента A прошло t шагов. Ориентиры ядро тоже находит само.

Из всех (программа, ориентир) выбирается самая надёжная на сейчас; при
равенстве — более простая. Её уверенность — честная оценка по опыту.
"""

from itertools import combinations, product

import numpy as np

from ..worlds import V
from .core import Core

LEAVES = 8      # символы 1..8 шагов назад
MAX_T = 12      # дальше «давно» не различается
PRIOR = 2.0     # сила скепсиса к новой программе


def _build_programs():
    pairs = list(combinations(range(LEAVES), 2))
    simple = np.array(pairs)                                   # (x, y)
    carry = np.array([(a[0], a[1], b[0], b[1]) for a, b in product(pairs, pairs)])
    return simple, carry


class CoreV2(Core):
    name = "ядро v2"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.experts.append(("rule",))
        self.E = len(self.experts)
        self.simple, self.carry = _build_programs()
        self.H = 2 * len(self.simple) + 2 * len(self.carry)
        self.cost = np.concatenate([np.zeros(2 * len(self.simple)),       # простота: короче — лучше
                                    np.full(2 * len(self.carry), 1e-3)])
        self.hits = np.zeros((self.H, V, MAX_T + 1), dtype=np.float32)
        self.tot = np.zeros((self.H, V, MAX_T + 1), dtype=np.float32)
        self._rstate = -1

    def _values(self):
        """Что предсказывает каждая программа сейчас (-1: не символ алфавита)."""
        h = self.hist
        X = np.array([h[-1 - i] if len(h) > i else 0 for i in range(LEAVES)])
        s = X[self.simple[:, 0]] + X[self.simple[:, 1]]
        c = X[self.carry[:, 0]] + X[self.carry[:, 1]] + (X[self.carry[:, 2]] + X[self.carry[:, 3]]) // 10
        v = np.concatenate([s % 10, s // 10, c % 10, c // 10])
        v[v >= V] = -1
        return v

    def _times(self):
        return np.minimum(len(self.hist) - self.last_seen, MAX_T).astype(int)

    def _special_probs(self, e):
        if e[0] != "rule":
            return super()._special_probs(e)
        self._vals, self._t = self._values(), self._times()
        cols = np.arange(V)
        hits, tot = self.hits[:, cols, self._t], self.tot[:, cols, self._t]   # (H, V)
        conf = (hits + PRIOR / V) / (tot + PRIOR) - self.cost[:, None]
        conf[self._vals < 0] = 0
        b = np.unravel_index(int(np.argmax(conf)), conf.shape)
        c = float(np.clip(conf[b], 1e-3, 1 - 1e-3))
        self._rstate = int(np.searchsorted((0.3, 0.6, 0.9), c))
        guess = self._vals[b[0]]
        if guess < 0 or c <= 1.0 / V:
            self._rstate = -1
            return np.full(V, 1.0 / V)
        p = np.full(V, (1 - c) / (V - 1))
        p[guess] = c
        return p

    def _learn_special(self, sym):
        right = (self._vals == sym).astype(np.float32)
        cols = np.arange(V)
        self.hits[:, cols, self._t] += right[:, None]
        self.tot[:, cols, self._t] += 1

    def _situation(self):
        return super()._situation() + (self._rstate,)
