"""Любопытство ко времени: что стоит посмотреть снова и что — проверить снова.

Два вопроса, которые раньше решала одна догадка «давно не видел — интересно»:

  где появляется видимое (regrow, шаг 4.28) — возвращаясь к клетке через g шагов,
      нашёл ли там что-то новое (еду, ключ…). Интерес к месту по перерыву учится из
      опыта, а не растёт линейно одинаково везде;
  где меняется скрытое (retest, шаг 4.29) — как часто здесь подтверждается перемена
      правил (новичок победил старое знание, hypotheses.py). Опыт «с этим в руках здесь»,
      которому Δt шагов, мог устареть с вероятностью 1 − e^(−λΔt): столько бит и
      обещает повторная попытка. В мире без перемен λ = 0 — ничего не меняется.

Вместе: видимое — по своей кривой, скрытое — по своей частоте перемен. Одна догадка
путала их: выученная кривая (ничего не появляется — незачем возвращаться) убирала и
бесцельное блуждание, которое случайно спасало агента от устаревшего знания (в
лаборатории «ключ 6 не подходит» — 300 шагов назад, до перемешивания).
"""

import math
from collections import defaultdict

from .grid import EMPTY, WALL

RG_BINS = 16        # корзины «не видел g шагов»: 2–3, 4–7, 8–15, … (по степеням двойки)
RG_MIN = 30         # меньше возвращений всего — опыта нет, остаётся догадка
RG_PRIOR = 30       # вес догадки, в возвращениях
RG_CALM = 200       # шагов после удивления, когда интерес — снова догадка
RT_PRIOR = 500      # перепроверка: шагов «без перемен» в догадке о частоте перемен


def rg_bin(g):
    return min(RG_BINS - 1, int(g).bit_length() - 1)


def rg_mid(b):
    return 1.5 * (1 << b)


class Revisit:
    """Что агент знает о том, как мир меняется со временем (видимое и скрытое)."""

    def __init__(self, stale, regrow=False, retest=False):
        self.stale, self.regrow, self.retest = stale, regrow, retest
        self.rg_n, self.rg_k = [0] * RG_BINS, [0] * RG_BINS   # возвращений / с новым, по корзинам
        self.changed = -RG_CALM                  # когда мир в последний раз удивил
        self.tried = {}                          # (тип, что в руках) -> когда пробовал
        self.both = defaultdict(set)             # тип -> какие исходы видел (стену не перепроверяю)
        self.n_changes, self.hazard = 0, 0.0     # подтверждённые перемены и их частота λ

    # -- видимое

    def look(self, gap, old, new):
        """Вернулся к клетке через gap шагов: была old, стала new."""
        if self.regrow and gap >= 2:
            b = rg_bin(gap)
            self.rg_n[b] += 1
            self.rg_k[b] += new != old and new not in (EMPTY, WALL)   # появилось новое

    def curve(self, now):
        """Интерес к клетке, не виденной g шагов (по корзинам g), 0..1: прежняя догадка
        min(1, g/stale), перераспределённая опытом. Множитель корзины — доля возвращений
        с чем-то новым в ней против средней доли по всем возвращениям: где после такого
        перерыва не находилось ничего, интерес гаснет; где находилось чаще — растёт.
        В среднем масштаб тот же (на него настроена формула решения). Чем больше
        возвращений в корзине, тем больше веры опыту (RG_PRIOR возвращений — поровну).
        Мир изменился (удивление у какой-то клетки) — опыт о прошлом мире не в счёт:
        RG_CALM шагов снова догадка."""
        guess = [min(1.0, rg_mid(b) / self.stale) for b in range(RG_BINS)]
        n_all, k_all = sum(self.rg_n), sum(self.rg_k)
        if n_all < RG_MIN or k_all == 0 or now - self.changed < RG_CALM:
            return guess
        avg = k_all / n_all
        return [min(1.0, g * (k / avg + RG_PRIOR) / (n + RG_PRIOR))
                for g, n, k in zip(guess, self.rg_n, self.rg_k)]

    def seen_for_plan(self, seen, now):
        """«Когда видел» так, чтобы прежняя формула плана min(1, (now − seen)/stale) дала
        выученный интерес: и C++-поиск, и Python-поиск получают одно и то же."""
        if not self.regrow:
            return seen
        curve = self.curve(now)
        out = {}
        for p, s in seen.items():
            g = now - s
            out[p] = s if g < 2 else now - round(curve[rg_bin(g)] * self.stale)
        return out

    def plan_curve(self, now):
        """Кривая для C++-поиска (он сам переводит «когда видел», как seen_for_plan),
        или None — без regrow «когда видел» остаётся как есть."""
        return self.curve(now) if self.regrow else None

    # -- скрытое

    def attempt(self, t, inv, moved, now, new_changes):
        """Попытка пройти в клетку типа t; new_changes — сколько перемен она подтвердила."""
        if not self.retest:
            return
        self.tried[(t, inv)] = now
        self.both[t].add(moved)
        self.n_changes += new_changes
        self.hazard = self.n_changes / (now + RT_PRIOR)

    def bits(self, t, inv, now):
        """Биты от повторной попытки «с этим в руках здесь»: вероятность, что опыт устарел.
        Непробованное и «всегда закрыто» — не здесь (это дело других частей любопытства)."""
        if not self.hazard or len(self.both[t]) < 2:
            return 0.0
        last = self.tried.get((t, inv))
        return 0.0 if last is None else 1.0 - math.exp(-self.hazard * (now - last))
