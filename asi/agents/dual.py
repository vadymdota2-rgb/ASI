"""Теория и привычка (шаги 4.72–4.73): у двери две модели правила.

Привычка — модель поколения, по которой агент строит план. Теория — та же модель со
смелыми находками (пути «ИЛИ» по отдельности, склейка «ИЛИ», строгий судья перемен —
шаги 4.69–4.70). Обе учатся на каждой попытке. По ходу, до исхода каждой попытки (не
задним числом), считаются их потери: за последние WINDOW попыток теория лучше на MARGIN
натов — агент ВЕРИТ ей (прогноз, ответ о правиле, «понял», мера знания — у неё); отстанет
так же — вера снова у привычки.

ДЕЙСТВУЕТ агент осторожно (шаг 4.73): план читает привычку, а если агент верит теории и
она у двери ждёт отказа, — для плана берётся меньшая из двух вероятностей: идти туда, где
проход ждут обе. Шаг 4.72 показал, почему так: получив дело, теория сама выбирает попытки
и идёт туда, где знает хуже, — модель, что действует, проверяется только на своих выборах.
Опыты «по-другому» (параметр other) учат только теорию.
"""
from collections import deque

import numpy as np

WINDOW = 40     # по скольким последним попыткам судить
MARGIN = 2.0    # на сколько натов лучше (или хуже) — чтобы сменить модель в деле


def _nll(p, moved):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -float(np.log(p if moved else 1 - p))


class Dual:
    """Две модели одной двери (Passability). План читает привычку; прогноз и ответ — от
    модели, которой агент верит (trusted — теории); учатся обе."""

    def __init__(self, habit, theory, window=WINDOW, margin=MARGIN):
        d = self.__dict__
        d["habit"], d["theory"], d["trusted"] = habit, theory, False
        d["diffs"], d["margin"], d["switches"] = deque(maxlen=window), margin, 0

    @property
    def models(self):
        return (self.habit, self.theory)

    @property
    def belief(self):
        return self.theory if self.trusted else self.habit

    @property
    def lead(self):
        """На сколько натов теория лучше привычки за последние попытки."""
        return float(sum(self.diffs))

    def __getattr__(self, k):                    # всё для плана и опытов — у привычки
        return getattr(self.__dict__["habit"], k)

    def __setattr__(self, k, v):
        for m in self.models:
            setattr(m, k, v)

    def predict(self, inv, when=None, ctx=None, simple=False, vote=True):
        """Прогноз веры: у неё равные по потерям гипотезы голосуют (tievote, шаг 4.77)."""
        return self.belief.predict(inv, when=when, ctx=ctx, simple=simple, vote=vote)

    def answer(self, inv, ctx=None, simple=False):
        return self.belief.answer(inv, ctx=ctx, simple=simple)

    def describe(self, names):
        return self.belief.describe(names)

    def plan_p(self, p, inv, ctx=None):
        """Вероятность прохода для плана: p привычки, а если агент верит теории — не
        больше, чем ждёт она (действовать там, где проход ждут обе)."""
        return min(p, self.theory.predict(inv, ctx=ctx)[0]) if self.trusted else p

    def learn(self, inv, moved, ctx=None, planned=None, trial=False):
        """Опыт «по-другому» (trial) учит только теорию: привычка помнит обычные попытки
        (проход вторым путём размыл бы её рецепт — шаг 4.68), и судить по нему нечестно —
        он нарочно поставлен против рецепта привычки."""
        if trial:
            self.theory.learn(inv, moved, ctx, planned=planned, trial=trial)
            return
        ph = self.habit.predict(inv, ctx=ctx)[0]
        pt = self.theory.predict(inv, ctx=ctx)[0]
        self.diffs.append(_nll(ph, moved) - _nll(pt, moved))
        for m in self.models:
            m.learn(inv, moved, ctx, planned=planned)
        lead, d = self.lead, self.__dict__
        if not self.trusted and lead >= self.margin:
            d["trusted"], d["switches"] = True, self.switches + 1
        elif self.trusted and lead <= -self.margin:
            d["trusted"], d["switches"] = False, self.switches + 1

    # изменения извне — в обе модели
    def go_timed(self):
        for m in self.models:
            m.go_timed()

    def undoubt(self):
        for m in self.models:
            m.undoubt()

    def add_item(self, item):
        for m in self.models:
            m.add_item(item)

    def notice_last(self, rare=None):
        """Ориентиры последней попытки (переход к правилу во времени по аналогии)."""
        for m in self.models:
            if m.hist:
                if rare is not None:
                    m.hist[-1][2]["rare"] = rare
                m.notice(m.hist[-1][2])
