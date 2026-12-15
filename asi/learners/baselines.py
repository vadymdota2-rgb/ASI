"""Базовые уровни. Любое наше ядро обязано их обогнать."""

import random

import numpy as np

from ..worlds import V
from .base import Learner


class Uniform(Learner):
    """Ничего не учит. Нижняя граница."""
    name = "случайный"

    def predict(self):
        return np.full(V, 1.0 / V)

    def update(self, sym):
        pass


class NGramMix(Learner):
    """Классика сжатия данных: смесь статистик контекстов длиной 0..6,
    веса экспертов по их недавней точности (байесовская смесь с забыванием)."""
    name = "статистика"

    def __init__(self, max_order=6, decay=0.98):
        self.K = max_order + 1
        self.counts = [dict() for _ in range(self.K)]
        self.loss = np.zeros(self.K)
        self.decay = decay
        self.hist = []

    def _expert_probs(self):
        out = []
        for k in range(self.K):
            if len(self.hist) < k:
                out.append(np.full(V, 1.0 / V))
                continue
            ctx = tuple(self.hist[len(self.hist) - k:])
            c = self.counts[k].get(ctx)
            out.append(np.full(V, 1.0 / V) if c is None else (c + 0.05) / (c.sum() + 0.05 * V))
        return np.array(out)

    def predict(self):
        self._p = self._expert_probs()
        w = np.exp(-(self.loss - self.loss.min()))
        w /= w.sum()
        return w @ self._p

    def update(self, sym):
        self.loss = self.decay * self.loss - np.log(self._p[:, sym])
        for k in range(self.K):
            if len(self.hist) >= k:
                ctx = tuple(self.hist[len(self.hist) - k:])
                self.counts[k].setdefault(ctx, np.zeros(V))[sym] += 1
        self.hist.append(sym)
        if len(self.hist) > 64:
            self.hist = self.hist[-64:]


class OnlineNet(Learner):
    """Маленькая нейросеть с нуля: видит 8 последних символов, учится
    градиентным спуском на каждом шаге и повторяет немного прошлого опыта."""
    name = "нейросеть"

    def __init__(self, window=8, hidden=64, lr=0.05, replay=4, seed=0):
        r = np.random.default_rng(seed)
        self.W, self.lr, self.replay = window, lr, replay
        self.W1 = r.normal(0, 0.3, (window * V, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = r.normal(0, 0.3, (hidden, V))
        self.b2 = np.zeros(V)
        self.hist = [0] * window
        self.buf = []
        self.rng = random.Random(seed)

    def _x(self, hist):
        x = np.zeros(self.W * V)
        for i, s in enumerate(hist[-self.W:]):
            x[i * V + s] = 1.0
        return x

    def _fwd(self, x):
        h = np.tanh(x @ self.W1 + self.b1)
        z = h @ self.W2 + self.b2
        p = np.exp(z - z.max())
        return h, p / p.sum()

    def _sgd(self, x, sym):
        h, p = self._fwd(x)
        g = p.copy()
        g[sym] -= 1
        gh = (self.W2 @ g) * (1 - h * h)
        self.W2 -= self.lr * np.outer(h, g)
        self.b2 -= self.lr * g
        self.W1 -= self.lr * np.outer(x, gh)
        self.b1 -= self.lr * gh

    def predict(self):
        self._xc = self._x(self.hist)
        return self._fwd(self._xc)[1]

    def update(self, sym):
        self._sgd(self._xc, sym)
        self.buf.append((self._xc, sym))
        if len(self.buf) > 5000:
            self.buf.pop(0)
        for _ in range(self.replay):
            self._sgd(*self.buf[self.rng.randrange(len(self.buf))])
        self.hist = self.hist[1:] + [sym]
