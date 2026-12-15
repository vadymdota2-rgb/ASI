"""Ядро v3: ядро v1 + поиск правил с растущим языком (черновик).

Ядро v2 искало программы в языке фиксированной глубины. Сложение столбиком
длиннее двух разрядов в такой язык не помещается: каждый следующий разряд
зависит от переноса из предыдущего, тот — из ещё более раннего, и так далее.

Человек решает это черновиком: пишет «1 в уме» и потом использует.
Ядро v3 делает так же:

  1. Язык-основа совсем маленький:  (x + y + s) % 10  и  (x + y + s) // 10,
     где x, y — символы 1..15 шагов назад, s — запись черновика 1..3 шагов
     назад или ничего.
  2. Когда правило вида «цифра = (сумма) % 10» доказано и только что сработало,
     ядро записывает в черновик «(сумма) // 10» — то, что осталось «в уме».
  3. Записи черновика становятся новыми кирпичиками. На них строятся правила
     следующего уровня, те дают новые записи, и язык растёт на столько
     уровней, сколько требует мир. Никто не говорит ядру, что это «перенос».

Как и в v2, правило верно не всегда, а в определённый момент: ядро само
находит символ-ориентир и сколько шагов прошло после него.
"""

from itertools import combinations

import numpy as np

from ..worlds import V
from .core import Core

LEAVES = 15     # символы 1..15 шагов назад
SCRATCH = 3     # записи черновика 1..3 шагов назад
MAX_T = 16      # дальше «давно» не различается
PRIOR = 2.0     # скепсис к новой программе
PROVEN = 0.8    # с какой уверенности правило считается доказанным


class CoreV3(Core):
    name = "ядро v3"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.experts.append(("rule",))
        self.E = len(self.experts)
        pairs = list(combinations(range(LEAVES), 2))
        P = np.array([(a, b, k) for a, b in pairs for k in range(SCRATCH + 1)])
        self.px, self.py, self.pk = P[:, 0], P[:, 1], P[:, 2]
        self.half = len(P)                       # первая половина: % 10, вторая: // 10
        self.H = 2 * self.half
        cost = np.where(self.pk > 0, 1e-3, 0.0)  # простота: без черновика — дешевле
        self.cost = np.concatenate([cost, cost])
        self.hits = np.zeros((self.H, V, MAX_T + 1), dtype=np.float32)
        self.tot = np.zeros((self.H, V, MAX_T + 1), dtype=np.float32)
        self.scratch = []                        # черновик: одна запись на каждый шаг
        self._rstate, self._best = -1, None

    def _values(self):
        h, sc = self.hist, self.scratch
        X = np.array([h[-1 - i] if len(h) > i else 0 for i in range(LEAVES)])
        S = np.array([0] + [sc[-i] if len(sc) >= i else 0 for i in range(1, SCRATCH + 1)])
        self._sum = X[self.px] + X[self.py] + S[self.pk]
        v = np.concatenate([self._sum % 10, self._sum // 10])
        v[v >= V] = -1
        return v

    def _special_probs(self, e):
        if e[0] != "rule":
            return super()._special_probs(e)
        self._vals = self._values()
        self._t = np.minimum(len(self.hist) - self.last_seen, MAX_T).astype(int)
        cols = np.arange(V)
        hits, tot = self.hits[:, cols, self._t], self.tot[:, cols, self._t]
        conf = (hits + PRIOR / V) / (tot + PRIOR) - self.cost[:, None]
        conf[self._vals < 0] = 0
        b = np.unravel_index(int(np.argmax(conf)), conf.shape)
        c = float(np.clip(conf[b], 1e-3, 1 - 1e-3))
        self._best, self._bconf = int(b[0]), c
        guess = self._vals[b[0]]
        if guess < 0 or c <= 1.0 / V:
            self._rstate = -1
            return np.full(V, 1.0 / V)
        self._rstate = int(np.searchsorted((0.3, 0.6, 0.9), c))
        p = np.full(V, (1 - c) / (V - 1))
        p[guess] = c
        return p

    def _learn_special(self, sym):
        right = (self._vals == sym).astype(np.float32)
        cols = np.arange(V)
        self.hits[:, cols, self._t] += right[:, None]
        self.tot[:, cols, self._t] += 1
        # черновик: доказанное правило «цифра = сумма % 10» сработало — записать, что осталось «в уме»
        b = self._best
        note = 0
        if b is not None and b < self.half and self._bconf >= PROVEN and self._vals[b] == sym:
            note = int(self._sum[b] // 10)
        self.scratch.append(note)

    def _situation(self):
        return super()._situation() + (self._rstate,)

    def explain(self, min_uses=20, min_acc=0.85):
        """Доказанные правила человеческим языком: по одному простейшему правилу
        на каждый момент после главного ориентира. [(точность, сколько раз, формула)]"""
        acc = self.hits / np.maximum(self.tot, 1)
        ok = (self.tot >= min_uses) & (acc >= min_acc)
        if not ok.any():
            return []
        anchor = int(np.argmax(ok.sum(axis=(0, 2))))  # ориентир, по которому доказано больше всего
        out = []
        for t in range(MAX_T + 1):
            hs = np.nonzero(ok[:, anchor, t])[0]
            if not len(hs):
                continue
            h = int(min(hs, key=lambda h: (-round(float(acc[h, anchor, t]), 3), self.cost[h])))
            i = h % self.half
            f = f"x[-{self.px[i] + 1}] + x[-{self.py[i] + 1}]"
            if self.pk[i]:
                f += f" + черновик[-{self.pk[i]}]"
            f = f"({f}) {'% 10' if h < self.half else '// 10'}"
            out.append((float(acc[h, anchor, t]), int(self.tot[h, anchor, t]),
                        f"через {t:2d} шаг. после «{anchor}»:  {f}"))
        return out
