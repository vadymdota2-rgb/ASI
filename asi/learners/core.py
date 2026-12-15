"""Ядро v1: смесь гипотез с быстрой памятью.

Идея: у разума несколько «экспертов», каждый — своя гипотеза о мире.
Кому верить, решается в каждой ситуации отдельно: по контексту и по тому,
кто недавно в такой ситуации был прав (байесовская смесь с забыванием).

Эксперты:
  • быстрые контексты (длина 0..6): запоминают с одного раза, почти без
    сглаживания — «увидел однажды, ожидаю снова»;
  • осторожные контексты (длина 1..2): сильное сглаживание, честны в шуме;
  • сопоставление с прошлым (как гиппокамп): находит в истории куски,
    совпадающие с текущим концом, и предсказывает, что было после них.
    Доверие к совпадению выучивается по его длине и свежести: «видел только
    что» и «видел давно» — разные вещи (рабочая память). Из всех найденных
    совпадений слушает то, которому выучено больше доверия, а смесь учитывает,
    насколько оно уверено;
  • относительная память: «следующий = символ k шагов назад» (k = 1..8),
    доверие к каждой гипотезе — своё для каждого последнего символа;
  • чувство времени: «сколько шагов прошло с тех пор, как я видел символ X»
    — по одному эксперту на каждый символ. Так замечаются ритмы и интервалы.

Чего здесь пока нет: обобщения правил (сложение он запоминает, а не понимает).
Это следующая версия.
"""

import numpy as np

from ..worlds import V
from .base import Learner

MATCH_LENS = (16, 8, 6, 4, 3, 2, 1)
RECENCY = (8, 16, 32, 128)  # насколько давно было найденное совпадение (шагов назад)
MAX_AGE = 33                # дальше этого «давно» не различается
MAX_OFFSET = 8              # «следующий = символ k шагов назад», k = 1..8
CONF_BINS = (0.3, 0.6, 0.9)  # уровни уверенности совпадения для выбора, кому верить


def _uniform():
    return np.full(V, 1.0 / V)


class Core(Learner):
    name = "ядро v1"

    def __init__(self, fast_orders=7, fast_alpha=0.02, slow_orders=(1, 2), slow_alpha=0.5,
                 decay=0.9, sharp=1.0):
        # эксперты: ("ctx", длина, сглаживание), ("age", символ, сглаживание), ("match",)
        self.experts = [("ctx", k, fast_alpha) for k in range(fast_orders)]
        self.experts += [("ctx", k, slow_alpha) for k in slow_orders]
        self.experts += [("age", x, fast_alpha) for x in range(V)]
        self.experts += [("off", k, 0.0) for k in range(1, MAX_OFFSET + 1)]
        self.experts += [("match",)]
        self.E = len(self.experts)
        self._orders = sorted({e[1] for e in self.experts if e[0] == "ctx"})
        self.counts = {}                          # контекст -> счётчики следующего символа
        self.where = {L: {} for L in MATCH_LENS}  # кусок истории -> где было продолжение
        # доверие к совпадению: [длина][свежесть] -> (верно, неверно)
        self.match_hits = np.ones((len(MATCH_LENS), len(RECENCY) + 1, 2))
        self.last_seen = np.full(V, -10**9)
        self.off_hits = {}                        # (k, последний символ) -> (верно, неверно)
        self.loss = {}                            # ситуация -> потери экспертов
        self.decay, self.sharp = decay, sharp
        self.hist = []

    # -- эксперты

    def _probs(self, key, alpha):
        c = self.counts.get(key)
        return _uniform() if c is None else (c + alpha) / (c.sum() + alpha * V)

    def _ctx_key(self, k):
        n = len(self.hist)
        return None if n < k else ("c", tuple(self.hist[n - k:]))

    def _age_key(self, x):
        return ("a", x, int(min(len(self.hist) - self.last_seen[x], MAX_AGE)))

    def _matches(self):
        """Все найденные совпадения: (длина, свежесть, догадка)."""
        n, out = len(self.hist), []
        for i, L in enumerate(MATCH_LENS):
            if n >= L:
                pos = self.where[L].get(tuple(self.hist[-L:]))
                if pos is not None:
                    age = n - pos
                    r = next((j for j, a in enumerate(RECENCY) if age <= a), len(RECENCY))
                    out.append((i, r, self.hist[pos]))
        return out

    def _match_probs(self):
        self._cands = self._matches()
        if not self._cands:
            self._mstate = -1
            return _uniform()
        conf = [self.match_hits[i, r, 0] / self.match_hits[i, r].sum() for i, r, _ in self._cands]
        b = int(np.argmax(conf))
        i, r, guess = self._cands[b]
        self._mstate = int(np.searchsorted(CONF_BINS, conf[b]))
        p = np.full(V, (1 - conf[b]) / (V - 1))
        p[guess] = conf[b]
        return p

    def _off_probs(self, k):
        """Гипотеза «следующий = символ k шагов назад», доверие — по последнему символу."""
        if len(self.hist) < k:
            return _uniform()
        h = self.off_hits.get((k, self.hist[-1]), np.ones(2))
        conf = h[0] / h.sum()
        p = np.full(V, (1 - conf) / (V - 1))
        p[self.hist[-k]] = conf
        return p

    def _special_probs(self, e):
        return self._match_probs()

    def _learn_special(self, sym):
        pass

    # -- смешивание

    def _situation(self):
        """Кому верить, решается по ситуации: последний символ + насколько уверенное совпадение."""
        return (self.hist[-1] if self.hist else -1, self._mstate)

    def predict(self):
        rows = []
        for e in self.experts:
            if e[0] == "ctx":
                k = self._ctx_key(e[1])
                rows.append(_uniform() if k is None else self._probs(k, e[2]))
            elif e[0] == "age":
                rows.append(self._probs(self._age_key(e[1]), e[2]))
            elif e[0] == "off":
                rows.append(self._off_probs(e[1]))
            else:
                rows.append(self._special_probs(e))
        self._P = np.array(rows)
        self._key = self._situation()
        L = self.loss.get(self._key)
        if L is None:
            L = np.zeros(self.E)
        w = np.exp(-self.sharp * (L - L.min()))
        w /= w.sum()
        p = w @ self._P
        return p / p.sum()

    def update(self, sym):
        L = self.loss.get(self._key, np.zeros(self.E))
        self.loss[self._key] = self.decay * L - np.log(np.maximum(self._P[:, sym], 1e-12))
        self._learn_special(sym)
        for i, r, guess in self._cands:  # каждое совпадение учится, насколько ему верить
            self.match_hits[i, r, 0 if guess == sym else 1] += 1
        if self.hist:
            for k in range(1, min(MAX_OFFSET, len(self.hist)) + 1):
                h = self.off_hits.setdefault((k, self.hist[-1]), np.ones(2))
                h[0 if self.hist[-k] == sym else 1] += 1
        keys = [self._ctx_key(k) for k in self._orders] + [self._age_key(x) for x in range(V)]
        for k in keys:
            if k is not None:
                self.counts.setdefault(k, np.zeros(V))[sym] += 1
        n = len(self.hist)
        for L in MATCH_LENS:
            if n >= L:
                self.where[L][tuple(self.hist[n - L:])] = n
        self.last_seen[sym] = n
        self.hist.append(sym)
