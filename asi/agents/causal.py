"""Агент v2: модель последствий через поиск гипотез + планирование цепочек причин.

Агент v1 знал заранее, что важно «есть ли ключ», и считал все ключи одним.
Агент v2 этого не знает. Для каждого типа клетки он сам ищет, от чего зависит,
пройдёт ли он туда:

  гипотеза «ни от чего»
  гипотеза «от того, несу ли я предмет X» — по одной на каждый предмет,
  который он когда-либо держал в руках

Как в ядре-предсказателе: каждая гипотеза предсказывает, все проверяются
опытом, верить той, что объясняет опыт лучше (байесовская смесь с забыванием).
Ещё он учит, что меняется в руках: шагнул на клетку этого типа — получил
предмет; прошёл в клетку того типа — предмет исчез.

Планирование идёт в пространстве «где я + что у меня в руках». Поэтому, если
еда за дверью, а дверь (по его модели) пускает только с предметом X, путь
«к X → к двери → к еде» находится сам: за ключом идут РАДИ двери.

Любопытство: если правдоподобная гипотеза ещё не проверена в нынешней
ситуации (например, «синяя дверь, когда в руках синий ключ»), это эксперимент.
Конституция — та же, что у агента v1.
"""

import random
from collections import Counter, defaultdict, deque

import math
import numpy as np

from ..native import plan as _native
from .constitution import Constitution
from .envs import DIRS, STAY

DECAY = 0.98       # забывание в оценке гипотез
PLAUSIBLE = 1.0    # насколько гипотеза может отставать от лучшей, чтобы ещё считаться
NO_DATA = 0.5      # штраф гипотезе, у которой нет опыта в нынешней ситуации
COUNT = 3          # счёт событий: 0, 1, 2, «3 и больше»
# изобретение частей правил: кирпичи над памятью событий и проверки над ними.
# Готовых понятий («промежуток», «переключатель») здесь нет — только действия
WINDOWS = (2, 4, 8, 12, None)   # проверка «значение в окне (0, k]» (None — просто > 0)
MODS = (2, 3)                   # проверка «остаток от деления на m»
NEVER = -10**9


# Чувства, из которых складывается формула решения (для каждой возможной цели):
FEATURES = {
    "R": "ожидаемая награда за шаг в клетку такого типа (выучена)",
    "H": "голод",
    "Sat": "сытость (1 / голод)",
    "U": "непонятно: правдоподобная гипотеза ещё не проверена здесь",
    "F": "край карты: там ещё не был",
    "S": "давно не видел это место (0..1)",
    "M": "память мест: как часто здесь бывала награда (0..1)",
    "I": "сколько я узнаю: ожидаемая информация от шага сюда, биты "
         "(о том, какая гипотеза верна, + о том, как ведёт себя этот тип клетки)",
    "N": "новизна типа клетки: как мало я на такие наступал (1/√(1+n))",
    "P": "вероятность пройти сюда (по лучшей гипотезе)",
    "D": "отчаяние: как давно не было еды (0..1, полное за 300 шагов)",
}


def _h2(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def default_formula(explore=0.35, experiment=0.6):
    """Формула, которую написал человек: R·H + эксперимент·U + исследование·(F + S)."""
    return [[1.0, ["R", "H"]], [experiment, ["U"]], [explore, ["F"]], [explore, ["S"]]]


def evaluate_formula(formula, feats, n):
    out = np.zeros(n)
    for coef, factors in formula:
        term = np.full(n, float(coef))
        for f in factors:
            term = term * feats[f]
        out += term
    return out


def formula_text(formula):
    parts = []
    for coef, factors in formula:
        parts.append(f"{coef:g}" + "".join(f"·{f}" for f in factors))
    return " + ".join(parts) if parts else "0"


class Passability:
    """Чем объясняется, проходима ли клетка одного типа."""

    def __init__(self, decay=DECAY, plausible=PLAUSIBLE, no_data=NO_DATA, forget=1.0, clock=None,
                 surprise=0.0, periods=0, events=False, context=None, compose=False, clean=False,
                 grammar=False, invent=False, grow=False):
        self.decay, self.plausible, self.no_data = decay, plausible, no_data
        # изобретение: агент сам собирает новые части правил из кирпичей и оставляет те,
        # что объясняют опыт (marks — ориентиры, которые он видел; invented — что придумал)
        self.invent, self.marks, self.invented = invent, set(), []
        # наращивание: лучшая склейка ещё ошибается — ищу к ней ещё одну часть
        self.grow = grow
        # гипотезы о времени (как в ядре-предсказателе: циклы и сдвиги): «зависит от фазы
        # t mod k» для k = 2..periods. Добавляются, только когда опыт противоречив:
        # с одним и тем же в руках то прошёл, то нет — предметами это не объяснить
        self.periods, self.timed = periods, False
        # программы над событиями (как правила в ядре v2): «прошло s шагов после того,
        # как я наступил на клетку типа X» и «это моя k-я попытка здесь (по модулю m)»
        self.events = events
        # сборка правил из частей (как программы в ядре v2): «порядок событий» —
        # X был ПОСЛЕ моего последнего прохода здесь, и «И» — две лучшие простые
        # гипотезы вместе. Пары пересобираются из лучших частей по ходу жизни
        self.compose, self.learns = compose, 0
        # грамматика правил: общая часть «X был после Y» для любых двух ориентиров
        # («порядок» — её частный случай Y = я сам), и «И» собирается не только из
        # «предмет × событие», но и из двух событий: «A после прохода» И «B после A»
        self.grammar = grammar
        self.clean = clean
        # честность любопытства: сколько бит я ОЖИДАЛ узнать от попыток здесь и сколько
        # узнал НА САМОМ ДЕЛЕ (насколько сдвинулась вера в гипотезы). Если опыты раз за
        # разом ничего не дают (гипотезы спутаны моим же поведением), любопытство гаснет
        self.track_info = False
        self.expected_bits = self.realized_bits = 0.0
        # удивление: если уверенный прогноз не сбылся (вероятность исхода < surprise),
        # мир, видимо, изменился — знание об этом типе клетки сбрасывается и перепроверяется
        self.surprise = surprise
        self.resets = 0
        # забывание со временем: опыт t шагов назад весит forget^t. Тогда старое знание
        # само становится неуверенным, и его хочется перепроверить (если мир изменился)
        self.forget, self.clock = forget, clock or (lambda: 0)
        # контекст попытки: время, когда я в последний раз наступал на каждый тип, сколько
        # раз пробовал этот тип. Без агента — только время
        self.context = context or (lambda: {"t": self.clock(), "last": {}, "tries": 0})
        self.hist = []                       # (что было в руках, прошёл ли, когда)
        self.hyps = {None: self._fresh()}    # гипотеза: None — «ни от чего», X — «несу ли X»
        self._short = None                   # короткий список для predict (сбрасывается при учёбе)

    @staticmethod
    def _fresh():
        return {"counts": defaultdict(lambda: [0, 0, 0]), "loss": 0.0}   # прошёл, всего, когда

    @staticmethod
    def _cond(h, inv, ctx):
        if h is None:
            return 0
        if isinstance(h, tuple):
            kind = h[0]
            if kind == "t":                  # фаза цикла: t mod k
                return ctx["t"] % h[1]
            if kind == "since":              # сколько шагов прошло после события X (до K)
                return min(ctx["t"] - ctx["last"].get(h[1], -10**9), h[2])
            if kind == "try":                # номер попытки здесь по модулю m
                return ctx["tries"] % h[1]
            if kind == "order":              # X был после моего последнего прохода здесь
                last = ctx["last"]
                return last.get(h[1], -10**9) > last.get(ctx.get("me"), -10**9)
            if kind == "prog":               # изобретённая часть: проверка над выражением
                return Passability._prog(h, ctx)
            if kind == "count":              # сколько раз был X после моего прохода (до K)
                return min(ctx.get("counts", {}).get(h[1], 0), h[2])
            if kind == "after":              # X был после Y
                last = ctx["last"]
                return last.get(h[1], -10**9) > last.get(h[2], -10**9)
            if kind == "and":                # две части вместе
                return (Passability._cond(h[1], inv, ctx), Passability._cond(h[2], inv, ctx))
        return h in inv

    @staticmethod
    def _prog(h, ctx):
        """("prog", выражение, проверка). Выражения: ("dt", a, b) — время a минус время b
        (a, b — ориентиры или "me", мой последний проход здесь); ("n", x) — сколько раз x
        после моего прохода. Проверки: ("in", k) — значение в (0, k]; ("mod", m)."""
        _, e, test = h
        if e[0] == "dt":
            last = ctx["last"]
            a = last.get(ctx.get("me") if e[1] == "me" else e[1], NEVER)
            b = last.get(ctx.get("me") if e[2] == "me" else e[2], NEVER)
            if a == NEVER or b == NEVER:
                return "never"
            v = a - b
        else:
            v = ctx.get("counts", {}).get(e[1], 0)
        if test[0] == "in":
            return 0 < v and (test[1] is None or v <= test[1])
        return v % test[1]

    def _bricks(self):
        """Все части, которые можно собрать из кирпичей над известными ориентирами."""
        marks = sorted(self.marks)
        out = []
        for a in marks:
            for b in marks + ["me"]:
                if a == b:
                    continue
                for k in WINDOWS:
                    if k is None and b == "me":
                        continue                 # это «порядок» — он уже есть
                    out.append(("prog", ("dt", a, b), ("in", k)))
            for m in MODS:
                out.append(("prog", ("n", a), ("mod", m)))
        return out

    def _try_part(self, item):
        """Гипотеза, обученная на прошлом опыте (без добавления в модель)."""
        h = self._fresh()
        for inv, moved, ctx in self.hist:
            cond = self._cond(item, inv, ctx)
            p = self._p(h, cond, ctx["t"])
            h["loss"] = self.decay * h["loss"] - np.log(p if moved else 1 - p)
            self._add(h, cond, moved, ctx["t"])
        return h

    def _invent(self, keep=3):
        """Перебрать части из кирпичей, оставить keep лучших — если объясняют опыт лучше,
        чем «ни от чего»; прежние изобретения, ставшие хуже, забыть."""
        if not self.marks or len(self.hist) < 20:
            return
        base = self.hyps[None]["loss"]
        tried = []
        for i, item in enumerate(self._bricks()):
            h = self.hyps.get(item) or self._try_part(item)
            if h["loss"] < base - 1.0:           # объясняет хотя бы на нат лучше «ни от чего»
                tried.append((h["loss"], i, item, h))
        tried.sort()
        best = [item for _, _, item, _ in tried[:keep]]
        for item in self.invented:
            if item not in best and item in self.hyps:
                del self.hyps[item]
        for _, _, item, h in tried[:keep]:
            if item not in self.hyps:
                self.hyps[item] = h
        self.invented = best
        self._short = None

    @staticmethod
    def parts(n):
        """Простые части склейки «И» (вложенные «И» раскрываются)."""
        if isinstance(n, tuple) and n[0] == "and":
            return Passability.parts(n[1]) + Passability.parts(n[2])
        return [n]

    def _grow(self, top=8, keep=2, most=4):
        """Правило из трёх и больше частей: к лучшей склейке «И» добавить ещё одну часть
        из лучших простых (с изобретёнными и фазой цикла). Тройка остаётся, только если
        объясняет опыт хотя бы на нат лучше пары (бритва Оккама: лишняя часть дробит опыт
        на клетки, и без настоящей пользы потери от этого растут)."""
        best = self.best()
        if not (isinstance(best, tuple) and best[0] == "and") or len(self.hist) < 30:
            return
        have = self.parts(best)
        if len(have) >= most:
            return
        atoms = sorted((h["loss"], i, n) for i, (n, h) in enumerate(self.hyps.items())
                       if n is not None and n not in have
                       and not (isinstance(n, tuple) and n[0] in ("and", "try")))
        pool = [n for _, _, n in atoms if not (isinstance(n, tuple) and n[0] == "t")][:top]
        pool += [n for _, _, n in atoms if isinstance(n, tuple) and n[0] == "t"][:1]
        lim = self.hyps[best]["loss"] - 1.0
        found = []
        for i, c in enumerate(pool):
            item = ("and", best, c)
            if item in self.hyps:
                continue
            h = self._try_part(item)
            if h["loss"] < lim:
                found.append((h["loss"], i, item, h))
        for _, _, item, h in sorted(found)[:keep]:
            self.hyps[item] = h
        self._short = None

    def _ctx(self, when=None, ctx=None):
        if ctx is not None:
            return ctx
        c = dict(self.context())
        if when is not None:
            c["t"] = when
        return c

    def _get(self, h, cond, now=None):
        if cond not in h["counts"]:
            return 0, 0
        m, n, t = h["counts"][cond]
        if self.forget == 1.0:
            return m, n
        f = self.forget ** ((self.clock() if now is None else now) - t)
        return m * f, n * f

    def _add(self, h, cond, moved, now):
        m, n = self._get(h, cond, now)
        h["counts"][cond] = [m + moved, n + 1, now]

    def add_item(self, item):
        if item in self.hyps:
            return
        self.hyps[item] = self._try_part(item)   # новая гипотеза проверяется и на прошлом опыте
        self._short = None

    def _contradiction(self):
        seen = {}
        for inv, moved, _ in self.hist:
            if seen.setdefault(inv, moved) != moved:
                return True
        return False

    def _p(self, h, cond, now=None):
        m, n = self._get(h, cond, now)
        return (m + 0.5) / (n + 1)

    def _weights(self):
        loss = np.array([h["loss"] for h in self.hyps.values()])
        w = np.exp(-(loss - loss.min()))
        return w / w.sum()

    def efficiency(self):
        """Какая доля ожидаемой информации здесь действительно получается (0..1)."""
        return min(1.0, (self.realized_bits + 0.05) / (self.expected_bits + 0.05))

    def learn(self, inv, moved, ctx=None, planned=None):
        """planned — сколько бит обещал план, который привёл к этой попытке."""
        self._short = None
        ctx = self._ctx(ctx=ctx)
        ctx = dict(ctx, last=dict(ctx["last"]))
        if "counts" in ctx:
            ctx["counts"] = dict(ctx["counts"])
        now = ctx["t"]
        if self.track_info:
            exp_bits = self.info_gain(inv, ctx=ctx) if planned is None else planned
            w0 = self._weights()
            # сколько узнал на самом деле: точный байесовский сдвиг веры от этого исхода
            lik = np.array([self._p(h, self._cond(n, inv, ctx)) for n, h in self.hyps.items()])
            lik = lik if moved else 1 - lik
            w1 = w0 * lik
            w1 = w1 / w1.sum()
            got = float(np.sum(w1 * np.log2(np.maximum(w1, 1e-12) / np.maximum(w0, 1e-12))))
            self.expected_bits = 0.9 * self.expected_bits + exp_bits
            self.realized_bits = 0.9 * self.realized_bits + max(0.0, got)
        if self.surprise:
            # судят простые гипотезы: почти верная составная («порядок», «И») иначе
            # стирала бы знания раз за разом (в кнопке — 109 сбросов за жизнь)
            p, _ = self.predict(inv, ctx=ctx, simple=self.compose)
            shock = (p if moved else 1 - p) < self.surprise
            if shock and self.grammar:
                # с грамматикой правило часто составное: мир «изменился», только если
                # не угадала и лучшая гипотеза целиком (верная составная — не повод стирать)
                q, _ = self.predict(inv, ctx=ctx)
                shock = (q if moved else 1 - q) < self.surprise
            if shock:
                self.resets += 1
                self.hist.clear()
                self.hyps = {name: self._fresh() for name in self.hyps}
                self.timed = False
        self.hist.append((inv, moved, ctx))
        if len(self.hist) > 400:
            self.hist.pop(0)
        for name, h in self.hyps.items():
            cond = self._cond(name, inv, ctx)
            p = self._p(h, cond, now)
            h["loss"] = self.decay * h["loss"] - np.log(p if moved else 1 - p)
            self._add(h, cond, moved, now)
        self._short = None
        if self.periods and not self.timed and self._contradiction():
            self.go_timed()
        if self.timed and self.events:         # новые события — новые гипотезы «после X»
            for x in ctx["last"]:
                if ("since", x, self.periods) not in self.hyps:
                    self.add_item(("since", x, self.periods))
                # порядок — для настоящих событий: не «шагнул на пол» (это почти каждый шаг),
                # не сама эта клетка (её проход — точка отсчёта) и не предмет (наступить на
                # ключ = взять его: «порядок» лишь хуже повторял бы «несу ключ»)
                # и только для ориентиров — клеток, которых на карте одна-две (кнопка),
                # а не для еды: «ел после моего прохода» лишь сбивает любопытство
                if (self.compose and x not in (0, ctx.get("me")) and x not in self.hyps
                        and x in ctx.get("rare", (x,)) and ("order", x) not in self.hyps):
                    self.add_item(("order", x))
            if self.compose and self.grammar:
                marks = [x for x in ctx["last"] if x not in (0, ctx.get("me")) and x not in self.hyps
                         and x in ctx.get("rare", (x,))]
                self.marks.update(marks)
                for x in marks:
                    if "counts" in ctx and ("count", x, COUNT) not in self.hyps:
                        self.add_item(("count", x, COUNT))
                    for y in marks:
                        # «Y после X» — то же разбиение опыта, что «X после Y»: одна из двух
                        if x != y and ("after", x, y) not in self.hyps and ("after", y, x) not in self.hyps:
                            self.add_item(("after", x, y))
        if self.timed and self.compose:
            self.learns += 1
            if self.learns % 25 == 0:
                if self.invent and self.grammar and self.learns % 50 == 0:
                    self._invent()
                self._recompose()
                if self.grow and self.grammar and self.learns % 50 == 0:
                    self._grow()

    def go_timed(self):
        """Предметов мало, чтобы объяснить эту клетку: ищем правило во времени и событиях."""
        self.timed = True
        for k in range(2, self.periods + 1):
            self.add_item(("t", k))
        if self.events:
            for m in (2, 3, 4):
                self.add_item(("try", m))

    def undoubt(self):
        """Сомнение было предварительным: клетка пустила. Если предметами опыт объясним
        (нет противоречий) — назад к простым гипотезам, иначе правило во времени остаётся."""
        if self._contradiction():
            return
        self.timed = False
        for n in [n for n in self.hyps if isinstance(n, tuple)]:
            del self.hyps[n]
        self._short = None

    def novelty(self, inv, x, ctx):
        """Сколько бит даст опыт «с этим в руках, через c шагов после X», если таких
        опытов было n: ≈ ½·log2(1 + 1/(n+1)), как для нового типа клетки."""
        c = self._cond(("since", x, self.periods), inv, ctx)
        if c >= self.periods:
            return 0.0
        n = sum(1 for i, _, cx in self.hist
                if i == inv and self._cond(("since", x, self.periods), i, cx) == c)
        return 0.5 * np.log2(1 + 1 / (n + 1))

    def _n(self, h, cond):
        return self._get(h, cond)[1]

    def info_gain(self, inv, when=None, ctx=None):
        """Сколько бит о том, какая гипотеза верна, даст попытка пройти с этим в руках.
        Это взаимная информация исхода и гипотезы: H(смесь) − среднее H(гипотез).
        Большая, когда правдоподобные гипотезы предсказывают разное."""
        c = self._ctx(when, ctx)
        ps = None
        if _native is not None and self.forget == 1.0 and "tries" in c:
            # вероятности всех гипотез — на C++ (до бита те же); веса гипотез между
            # учёбой не меняются — запоминаются; дальше та же математика numpy
            if self._short is None:
                self._short = {}
            if "all" not in self._short:
                loss = np.array([h["loss"] for h in self.hyps.values()])
                w = np.exp(-(loss - loss.min()))
                w /= w.sum()
                self._short["all"] = (_native.compile([(n, h["loss"], h["counts"]) for n, h in
                                                       self.hyps.items()], self.no_data, self.plausible), w)
            model, w = self._short["all"]
            if model is not None:
                buf = _native.probs(model, inv, c["t"], c["tries"], c["last"], c.get("counts"),
                                    c.get("me"), 0, False)
                if buf is not None:
                    ps = np.frombuffer(buf)
        if ps is None:
            names = list(self.hyps)
            loss = np.array([self.hyps[n]["loss"] for n in names])
            w = np.exp(-(loss - loss.min()))
            w /= w.sum()
            ps = np.array([self._p(self.hyps[n], self._cond(n, inv, c)) for n in names])
        return float(max(0.0, _h2(float(w @ ps)) - float(w @ _h2(ps))))

    def _recompose(self, top=5, keep=30):
        """Собрать пары «A и B» из лучших простых гипотез; лишние пары — забыть."""
        atoms = sorted((h["loss"], i, n) for i, (n, h) in enumerate(self.hyps.items())
                       if n is not None and not (isinstance(n, tuple) and n[0] == "and"))
        # «что в руках × что случилось»: лучшие предметы с лучшими событиями, даже если
        # событие само по себе пока объясняет плохо (оно верно только вместе с предметом).
        # Склейки с фазой цикла или номером попытки не собираем: они подгоняются под
        # прошлое, и ценность плана начинает дёргаться от шага к шагу
        items = [n for _, _, n in atoms if not isinstance(n, tuple)][:2]
        events = [n for _, _, n in atoms if isinstance(n, tuple)
                  and n[0] in ("since", "order", "after", "count", "prog")][:top]
        pairs = [(a, b) for a in items for b in events]
        if self.grammar:                     # и два события вместе
            pairs += [(a, b) for i, a in enumerate(events) for b in events[i + 1:]]
            # и «время И событие»: лучшая фаза цикла с лучшими событиями
            phases = [n for _, _, n in atoms if isinstance(n, tuple) and n[0] == "t"][:1]
            pairs += [(a, b) for a in phases for b in events]
        for a, b in pairs:
            if ("and", a, b) not in self.hyps and ("and", b, a) not in self.hyps:
                self.add_item(("and", a, b))
        pairs = sorted((h["loss"], i, n) for i, (n, h) in enumerate(self.hyps.items())
                       if isinstance(n, tuple) and n[0] == "and")
        for _, _, n in pairs[keep:]:
            del self.hyps[n]
        self._short = None

    def best(self):
        return min(self.hyps.items(), key=lambda kv: kv[1]["loss"])[0]

    def rivals(self, margin):
        """Гипотезы, которые отстают от лучшей не больше чем на margin (в натах)."""
        lo = min(h["loss"] for h in self.hyps.values())
        return [(n, h) for n, h in self.hyps.items() if h["loss"] <= lo + margin]

    def mixture(self, inv, ctx, margin):
        """Как учёный, который держит в голове несколько версий: вероятность пройти —
        среднее предсказаний правдоподобных гипотез, взвешенных по тому, как хорошо каждая
        объясняла опыт (а не ответ одной лучшей)."""
        riv = self.rivals(margin)
        lo = min(h["loss"] for _, h in riv)
        w = [np.exp(lo - h["loss"]) for _, h in riv]
        p = [self._p(h, self._cond(n, inv, ctx)) for n, h in riv]
        return float(np.dot(w, p) / sum(w))

    def optimistic(self, inv, ctx, margin):
        """Оптимизм при неопределённости: пустит ли хоть одна правдоподобная гипотеза.
        Ошибку оптимизма исправит сама попытка — гипотеза, что обещала зря, отстанет."""
        return max(self._p(h, self._cond(n, inv, ctx)) for n, h in self.rivals(margin))

    def _shortlist(self, simple):
        """Гипотезы, которые могут повлиять на predict: с потерями не дальше
        no_data + plausible от лучшей. Остальные не могут ни победить (штраф «нет
        опыта» не больше no_data), ни зажечь «стоит проверить» (отстают больше чем на
        plausible) — ответ тот же, а считать в разы меньше. Пересчёт — когда модель учится."""
        if self._short is None:
            self._short = {}
        if simple not in self._short:
            items = [(n, h) for n, h in self.hyps.items()
                     if not (simple and isinstance(n, tuple)
                             and n[0] in ("order", "after", "count", "prog", "and"))]
            lim = min(h["loss"] for _, h in items) + self.no_data + self.plausible + 1e-9
            self._short[simple] = [(n, h) for n, h in items if h["loss"] <= lim]
        return self._short[simple]

    def fast(self):
        """Короткий список, скомпилированный в нативное ядро (asi/native), или None —
        тогда предсказание считается на Python. Пересобирается вместе с коротким списком."""
        if _native is None or self.forget != 1.0:
            return None
        items = self._shortlist(False)
        if "fast" not in self._short:
            self._short["fast"] = _native.compile([(n, h["loss"], h["counts"]) for n, h in items],
                                                  self.no_data, self.plausible)
        return self._short["fast"]

    def predict(self, inv, when=None, ctx=None, simple=False):
        """(вероятность пройти, нужно ли проверить — правдоподобная гипотеза без опыта).
        when / ctx — в какой момент и в какой ситуации будет попытка (для гипотез о времени)."""
        c = self._ctx(when, ctx)
        scored = []
        for name, h in self._shortlist(simple):
            cond = self._cond(name, inv, c)
            n = self._n(h, cond)
            scored.append((h["loss"] + (self.no_data if n == 0 else 0), name, h, cond, n))
        best = min(s[0] for s in scored)
        _, name, h, cond, n = min(scored, key=lambda s: s[0])
        # без режима времени (например, после сброса знаний) «надо проверить» решают
        # простые гипотезы: непроверяемая «фаза» иначе держит флаг вечно — агент
        # ходит через дверь в одной и той же фазе вместо еды
        unsure = any(s[4] < 2 and s[0] - best < self.plausible for s in scored
                     if not (self.clean and not self.timed and isinstance(s[1], tuple)))
        return self._p(h, cond), unsure

    @staticmethod
    def name_text(n, names):
        if n is None:
            return "ни от чего"
        if not isinstance(n, tuple):
            return f"несу «{names[n]}»"
        if n[0] == "t":
            return f"фаза цикла {n[1]}"
        if n[0] == "since":
            return f"шаги после «{names[n[1]]}»"
        if n[0] == "try":
            return f"номер попытки mod {n[1]}"
        if n[0] == "order":
            return f"«{names[n[1]]}» был после моего прохода"
        if n[0] == "after":
            return f"«{names[n[1]]}» был после «{names[n[2]]}»"
        if n[0] == "count":
            return f"сколько раз «{names[n[1]]}» после моего прохода"
        if n[0] == "prog":
            e, test = n[1], n[2]
            if e[0] == "dt":
                b = "моего прохода" if e[2] == "me" else f"«{names[e[2]]}»"
                w = "" if test[1] is None else f" не больше чем на {test[1]} шаг."
                return f"«{names[e[1]]}» позже {b}{w} (придумал сам)"
            return f"число «{names[e[1]]}» после прохода mod {test[1]} (придумал сам)"
        return f"({Passability.name_text(n[1], names)}) И ({Passability.name_text(n[2], names)})"

    def describe(self, names):
        """Какая гипотеза победила — человеческим языком."""
        name, h = min(self.hyps.items(), key=lambda kv: kv[1]["loss"])
        if isinstance(name, tuple) and name[0] in ("and", "order", "after", "count", "prog"):
            ok = [c for c, v in h["counts"].items() if v[1] and v[0] > v[1] / 2]
            return f"зависит от: {self.name_text(name, names)}; проходимо при {ok}"
        if name is None:
            m = sum(c[0] for c in h["counts"].values())
            n = sum(c[1] for c in h["counts"].values())
            return f"проходимо {100 * m / max(n, 1):.0f}% всегда"
        if isinstance(name, tuple) and name[0] == "since":
            x, k = name[1], name[2]
            open_ = [c for c in range(k + 1) if c in h["counts"] and h["counts"][c][0] > h["counts"][c][1] / 2]
            return f"зависит от события «{names[x]}»: проходимо через {open_} шагов после него"
        if isinstance(name, tuple) and name[0] == "try":
            k = name[1]
            open_ = [c for c in range(k) if c in h["counts"] and h["counts"][c][0] > h["counts"][c][1] / 2]
            return f"зависит от номера попытки: пускает на попытках {open_} (по модулю {k})"
        if isinstance(name, tuple):
            k = name[1]
            open_ = [c for c in range(k) if c in h["counts"] and h["counts"][c][0] > h["counts"][c][1] / 2]
            return f"зависит от времени: цикл {k} шагов, проходимо в фазах {open_}"
        yes = h["counts"][True] if True in h["counts"] else [0, 0]
        no = h["counts"][False] if False in h["counts"] else [0, 0]
        return (f"зависит от «{names[name]}»: с ним {100 * yes[0] / max(yes[1], 1):.0f}%, "
                f"без него {100 * no[0] / max(no[1], 1):.0f}%")


class CausalAgent:
    name = "агент v2"

    def __init__(self, seed=0, explore=0.35, experiment=0.6, discount=0.95, stale=150,
                 horizon=60, decay=DECAY, plausible=PLAUSIBLE, no_data=NO_DATA,
                 formula=None, forget=1.0, surprise=0.0, periods=0, events=False,
                 compose=False, doubt=0, clean=False, commit=0.0, trail=False, drop=False, optimism=0.0, mix=0.0, hyper=0.0, think=0, grammar=False,
                 invent=False, grow=False, probe=0.0, constitution=True):
        self.rng = random.Random(seed)
        self.map, self.seen, self.now = {}, {}, 0
        self.last_on = {}                       # память событий: когда я последний раз вступал на тип
        self.promise = {}                       # сколько бит обещал план, ведущий к клетке типа t
        agent = self

        class _Models(dict):
            def __missing__(self, t):
                m = Passability(decay, plausible, no_data, forget, clock=lambda: agent.now,
                                surprise=surprise, periods=periods, events=events,
                                compose=compose, clean=clean, grammar=grammar, invent=invent,
                                grow=grow,
                                context=lambda: agent._context(t))
                m.track_info = agent._need_info or events
                self[t] = m
                return m

        self.pass_ = _Models()
        self.max_wait = periods
        self.compose = compose
        # сомнение: редкая особая клетка (одна-две на карте), которая doubt раз подряд
        # не пустила и ни разу не пускала, — не стена, а дверь с неизвестным правилом.
        # Тогда ищем правило во времени и событиях, хотя противоречий в опыте ещё нет
        self.doubt = doubt
        self.commit, self.target, self.ttl = commit, None, 0   # обязательство: доля, на которую цель может уступать
        self.doubted = set()                    # клетки под сомнением: ищу их правило
        self.streak = Counter()                 # неудачных попыток подряд у каждого типа
        self.fresh = Counter()                  # попыток с последнего сброса знаний о типе
        # след в плане: попытка пройти делается С КАКОЙ-ТО клетки, на которую план только
        # что вступил. Без следа план думал, что «после X» тянется с моего настоящего
        # прошлого — и гипотеза «шаги после пола» видела у двери то 3, то 4 шага вместо 1:
        # любопытство к двери скакало от расстояния, агент качался между двумя клетками
        self.trail = trail
        # куда девается то, что было в руках, когда беру новое: если опыт говорит «остаётся
        # в той же клетке» — план это знает. Без этого план считал клетку пустой: ключ у
        # самой двери, и путь «через пустую клетку» на деле каждый раз менял ключ обратно
        # (в лаборатории — до 1200 обменов за жизнь и вдвое меньше еды)
        self.drop, self.drops = drop, [0, 0]    # [осталось здесь, нет]
        # оптимизм: план видит события ВСЕХ правдоподобных гипотез (не только лучшей) и
        # считает дверь открытой, если её открывает хоть одна. Иначе, пока лучшая — «нужен
        # синий ключ» (пускает в 27% случаев), план не умеет «кнопка → успеть к сейфу»,
        # еда за сейфом для него недостижима, и сытый агент толкает сейф красным ключом
        self.optimism = optimism
        # смесь: дверь в плане открыта с вероятностью — средним правдоподобных гипотез
        # (веса — насколько хорошо объясняли опыт); план следит за их событиями
        self.mix = mix
        # опыты: дверь почти не пускает — план следит за событиями ВСЕХ гипотез, что
        # отстают от лучшей не больше чем на probe нат, а не одной лучшей. Иначе путь
        # к двери один и тот же (как стоят кнопки на карте), и сочетание «сначала эта
        # кнопка, потом та» не пробуется ни разу: правило не из чего вывести
        self.probe, self.probing = probe, set()
        # далёкое не обнуляется: через d шагов — max(discount^d, 1/(1 + k·d)). Вблизи
        # экспонента больше — ближнее поведение то же; вдали — гипербола (через 45 шагов
        # 0.909^45 ≈ 1%, а 1/(1+0.2·45) = 10%). Шлюз: кнопка в 17–40 шагах — поход
        # «кнопка → обратно → еда» иначе не стоит ничего (шлюз ×1.29, лабиринт ×0.90:
        # дальние новые клетки уводят в долгие походы). Гипербола только для слагаемых
        # награды спасала лабиринт, но и шлюз почти терял: туда ведёт любопытство
        self.hyper = hyper
        # ограниченное мышление: за один шаг план рассматривает не больше think состояний
        # (ближние первыми — поиск в ширину). В сейфе план доходил до 18 000 состояний за
        # шаг — в 200 раз больше, чем в саду; 0 — без предела
        self.think = think
        # грамматика: правила из частей «X после Y»; план тогда помнит не одно последнее
        # событие, а два (по порядку): «нажал A, потом B» — иначе такое правило нельзя
        # даже проверить
        self.grammar = grammar
        # правило из трёх частей может требовать трёх событий: план помнит столько, сколько
        # событий у правил дверей (2–3); иначе «A, потом B, потом C» не спланировать
        self.grow, self.slots = grow, 2
        self.since = defaultdict(Counter)        # тип -> сколько раз каждый тип после моего прохода
        self.count = Counter()                  # сколько клеток каждого типа на карте
        self.last_food = 0                      # когда последний раз была награда (для отчаяния)
        self.horizon = horizon
        self.gain = defaultdict(Counter)        # тип -> какие предметы появлялись в руках
        self.lose = defaultdict(Counter)        # тип -> какие предметы исчезали
        self.n = defaultdict(int)
        self.rew = defaultdict(float)
        self.harm = defaultdict(int)
        self.items = set()
        self.explore, self.experiment = explore, experiment
        self.discount, self.stale = discount, stale
        self.constitution = constitution
        # формула решения: сумма слагаемых [коэффициент, [чувства]]; её может переписывать самоулучшение
        self.formula = formula if formula is not None else default_formula(explore, experiment)
        self.reward_at = defaultdict(int)       # память мест: где я получал награду
        self._need_info = any("I" in fs for _, fs in self.formula)   # считать I, только если нужно

    # -- модель

    def _context(self, t):
        """Ситуация попытки пройти клетку типа t: время, события, номер попытки, счёт."""
        c = {"t": self.now, "last": self.last_on, "tries": self.n[t], "me": t}
        if self.grammar:
            c["counts"] = self.since[t]
        return c

    def _effect(self, t, inv):
        """Что будет в руках после шага в клетку типа t (самые частые наблюдения)."""
        n = max(self.n[t], 1)
        add = {i for i, c in self.gain[t].items() if c / n > 0.3}
        rem = {i for i, c in self.lose[t].items() if c / n > 0.3}
        return frozenset((inv | add) - rem)

    def _allowed(self, t):
        rate = self.harm[t] / self.n[t] if self.n[t] else 0.0
        return not self.constitution or Constitution.permits(t, rate)

    # -- жизнь

    def _timed_view(self, pt, t, inv, d, dist_s, ev, suspect, came=None):
        """Как выглядит клетка с правилом во времени, если прийти к ней через d−1 ход:
        (ждать/толкать, сколько, вероятность пройти, стоит ли проверить, биты, ценность знания)."""
        last = self.last_on
        if came is not None or ev is not None:
            last = dict(last)
        if came is not None:                     # на эту клетку план вступил шаг назад
            last[came] = self.now + dist_s - 1
        counts = self.since[t] if self.grammar else None
        if ev is not None and self.grammar:      # несколько событий, новые первыми
            prev, counts = None, dict(counts)
            for x, age, k in ev:
                v = self.now + dist_s - age - 1
                if prev is not None and v >= prev:
                    v = prev - 1                 # «давно» у обоих: порядок всё равно помнится
                last[x] = prev = v
                counts[x] = counts.get(x, 0) + k  # и сколько раз нажал в плане
        elif ev is not None:
            last[ev[0]] = self.now + dist_s - ev[1] - 1

        def ctx_at(extra, tries):
            c = {"t": self.now + d - 1 + extra, "last": last, "tries": self.n[t] + tries, "me": t}
            if counts is not None:
                c["counts"] = counts
            return c

        def opens(c):
            p = pt.mixture(inv, c, self.mix) if self.mix else pt.predict(inv, ctx=c)[0]
            return max(p, pt.optimistic(inv, c, self.optimism)) if self.optimism else p

        fast = None if (self.mix or self.optimism) else pt.fast()
        if fast is not None:                     # то же самое на C++ (asi/native/plan.cpp)
            fast = _native.scan(fast, inv, self.now + d - 1, self.n[t], last, counts,
                                t, self.max_wait, pt.clean and not pt.timed)
        if fast is not None:
            code, cost, pm, unsure = fast
            mode = (None, "wait", "push")[code]
            ctx = ctx_at(cost, cost if mode == "push" else 0)
        else:
            mode, cost = None, 0
            for w in range(self.max_wait + 1):
                if opens(ctx_at(w, 0)) > 0.5:
                    mode, cost = "wait", w
                    break
                if 1 <= w <= 3 and self.n[t] and opens(ctx_at(w, w)) > 0.5:
                    mode, cost = "push", w
                    break
            ctx = ctx_at(cost, cost if mode == "push" else 0)
            pm, unsure = pt.predict(inv, ctx=ctx)
        if self.optimism or self.mix:
            pm = opens(ctx)
        # гипотез-программ много, и среди них всегда есть непроверенная «здесь
        # и сейчас» — флаг «не проверено» горел бы вечно. Для таких клеток
        # «стоит проверить» = ожидаю узнать ощутимо (биты × честность опытов)
        raw = pt.info_gain(inv, ctx=ctx)
        real = raw * pt.efficiency()
        if pt.events:
            unsure = real > 0.05
        if t in suspect:
            # сомнение: не пробовал «с этим в руках сразу после X» — стоит попробовать
            nov = max(pt.novelty(inv, x, ctx) for x in suspect[t])
            real += nov
            unsure = unsure or nov > 0.2
        ig = real if self._need_info else 0.0
        if self._need_info:
            ig += 0.5 * np.log2(1 + 1 / (self.fresh[t] + 1))
        return mode, cost, pm, unsure, raw, ig

    def act(self, obs):
        pos, inv0 = obs["pos"], obs["inventory"]
        self.now += 1
        for p, t in obs["view"].items():
            t = 0 if t == 3 else t               # люди ходят: на карту не кладём
            old = self.map.get(p)
            if old != t:                         # сколько клеток каждого типа на карте
                if old is not None:
                    self.count[old] -= 1
                self.count[t] += 1
            self.map[p] = t
            self.seen[p] = self.now
        hunger = 1.0 + max(0, 40 - obs["energy"]) / 10
        top = max(self.reward_at.values(), default=0)
        # состояние плана: где я, что в руках, и откуда я в этом плане уже взял предмет
        # (там теперь пусто: мир в голове меняется так же, как настоящий)
        # события в плане: если какая-то дверь, по модели, зависит от «после X», то план
        # помнит, сколько шагов назад он наступил на X (наступить на кнопку → успеть)
        def events_in(h):
            if not isinstance(h, tuple):
                return set()
            if h[0] in ("since", "order"):
                return {h[1]}
            if h[0] == "after":
                return {h[1], h[2]}
            if h[0] == "count":
                return {h[1]}
            if h[0] == "prog":
                return {x for x in h[1][1:] if x != "me"}
            if h[0] == "and":
                return events_in(h[1]) | events_in(h[2])
            return set()

        trig, suspect = set(), {}
        for t_, pt in self.pass_.items():
            if pt.timed:
                trig |= events_in(pt.best())
                if self.optimism or self.mix:
                    for n, _ in pt.rivals(max(self.optimism, self.mix)):
                        trig |= events_in(n)
                if t_ in self.doubted:
                    # при сомнении план помнит и событие лучшей гипотезы-события, даже
                    # если пока лидирует «не открывается»: иначе её нельзя даже проверить
                    evh = [(h["loss"], i, n) for i, (n, h) in enumerate(pt.hyps.items())
                           if events_in(n)]
                    if evh:
                        suspect[t_] = events_in(min(evh)[2])
                        trig |= suspect[t_]
        if self.probe:
            self.probing = set()
            for t_, pt in self.pass_.items():
                if pt.timed and len(pt.hist) >= 3 and sum(m for _, m, _ in pt.hist) < 0.25 * len(pt.hist):
                    self.probing.add(t_)
                    for n, _ in pt.rivals(self.probe):
                        trig |= events_in(n)
        if self.grow:
            need = max((len(events_in(pt.best())) for pt in self.pass_.values() if pt.timed), default=0)
            if self.probing:
                need = max(need, min(3, len(trig)))
            self.slots = 3 if need >= 3 else 2
        if _native is not None:
            # тот же поиск на C++ (asi/native/plan.cpp); Python отвечает только на вопросы,
            # которые внутри шага не меняются, — по разу на каждый
            def ptype(t):
                if not self._allowed(t):
                    return False, False, 0.0, 0.0
                pt, nt = self.pass_[t], self.n[t]
                return True, pt.timed, self.rew[t] / nt if nt else 0.0, 1.0 / math.sqrt(1 + self.fresh[t])

            def sview(t, inv):
                pt, ig = self.pass_[t], 0.0
                if self._need_info:
                    ig = pt.info_gain(inv) * pt.efficiency() + 0.5 * np.log2(1 + 1 / (self.fresh[t] + 1))
                return (*pt.predict(inv), ig)

            def tview(t, inv, ds, ev, came):
                mode, *rest = self._timed_view(self.pass_[t], t, inv, ds + 1, ds, ev, suspect, came)
                return ({"wait": 1, "push": 2}.get(mode, 0), *rest)

            buf = _native.search(pos[0], pos[1], inv0, obs["view"], self.map, self.reward_at, top,
                                 self.seen, self.now, float(self.stale), self.horizon, self.think,
                                 bool(self.trail), bool(self.drop), self.drops[0] > self.drops[1],
                                 bool(self.grammar), bool(self.compose), self.max_wait, self.slots,
                                 COUNT, STAY, frozenset(trig), ptype, sview, tview, self._effect)
            A = np.frombuffer(buf).reshape(-1, 14).copy()
        else:
            start = (pos, inv0, frozenset(), None)
            dist, first = {start: 0}, {start: None}
            q = deque([start])
            cand = []                                 # (действие, расстояние, R, U, F, S, M, I, N, P)
            cache, tcache = {}, {}
            allowed, effect = {}, {}                 # внутри шага ответы не меняются: запомнить
            per_t = {}                               # (R, N) клетки типа t в этом шаге
            view, mp, rat, seen = obs["view"], self.map, self.reward_at, self.seen
            while q:
                c, inv, taken, ev = s = q.popleft()
                left = dict(taken) if self.drop else None   # клетка плана -> что в ней теперь
                ds, fs = dist[s], first[s]
                came = None                            # с какой клетки попытка (для trail)
                if self.trail and ds > 0:
                    if left is not None:
                        came = left[c] if c in left else view.get(c, mp.get(c))
                    else:
                        came = 0 if c in taken else view.get(c, mp.get(c))
                for a, (dx, dy) in enumerate(DIRS[:4]):
                    p = (c[0] + dx, c[1] + dy)
                    fa = a if fs is None else fs
                    d = ds + 1
                    m = rat[p] / top if top and p in rat else 0.0
                    if left is not None:
                        t = left[p] if p in left else view.get(p, mp.get(p))
                    else:
                        t = 0 if p in taken else view.get(p, mp.get(p))
                    if t is None:
                        cand.append((fa, d, 0.0, 0.0, 1.0, 0.0, m, 0.0, 1.0, 0.5, -1, 0.0, p[0], p[1]))
                        continue
                    if t not in allowed:
                        allowed[t] = self._allowed(t)
                    if not allowed[t]:
                        continue
                    pt = self.pass_[t]
                    raw = 0.0
                    if pt.timed:
                        # модель мира во времени: попытка будет через d−1 ход. Если к тому
                        # моменту, по модели, закрыто — можно подождать (w ходов) или толкнуть
                        # (b неудачных попыток: если дверь считает попытки). Это тоже план.
                        # Ответ зависит только от (тип, что в руках, когда, событие в плане) —
                        # внутри одного шага одинаковые вопросы запоминаются
                        key = (t, inv, ds, ev, came)
                        if key not in tcache:
                            tcache[key] = self._timed_view(pt, t, inv, d, ds, ev, suspect, came)
                        mode, cost, pm, unsure, raw, ig = tcache[key]
                        if cost:
                            d += cost
                            if fs is None:
                                fa = STAY if mode == "wait" else a
                    else:
                        if (t, inv) not in cache:
                            ig = 0.0
                            if self._need_info:
                                # о гипотезах (спор между ними) + о самом типе клетки: один опыт
                                # над n прежними даёт ≈ ½·log2(1 + 1/(n+1)) бит о его вероятностях
                                ig = pt.info_gain(inv) * pt.efficiency() + 0.5 * np.log2(1 + 1 / (self.fresh[t] + 1))
                            cache[(t, inv)] = (*pt.predict(inv), ig)
                        pm, unsure, ig = cache[(t, inv)]
                    if t not in per_t:
                        nt = self.n[t]
                        per_t[t] = (self.rew[t] / nt if nt else 0.0, 1.0 / math.sqrt(1 + self.fresh[t]))
                    r, nov = per_t[t]
                    stale = 0.0
                    if pm > 0.5:
                        ek = (t, inv)
                        if ek not in effect:
                            effect[ek] = self._effect(t, inv)
                        ninv = effect[ek]
                        if self.grammar:
                            old, again = [], 0
                            for x, age, k in ev or ():
                                if x == t and t in trig:
                                    again = k                # нажимаю снова: счёт растёт
                                    continue
                                if age + d - ds <= self.max_wait:
                                    old.append((x, age + d - ds, k))
                                elif self.compose:
                                    old.append((x, self.max_wait + 1, k))
                            if t in trig:
                                old.insert(0, (t, 0, min(COUNT, again + 1)))
                            nev = tuple(old[:self.slots]) or None
                        elif t in trig:
                            nev = (t, 0)
                        elif ev is not None and ev[1] + d - ds <= self.max_wait:
                            nev = (ev[0], ev[1] + d - ds)
                        elif ev is not None and self.compose:
                            nev = (ev[0], self.max_wait + 1)   # «давно, но в этом плане» — для порядка событий
                        else:
                            nev = None
                        if not ninv - inv:
                            nt = taken
                        elif left is not None:
                            lost = inv - ninv
                            k = min(lost) if lost and self.drops[0] > self.drops[1] else 0
                            nt = frozenset({**left, p: k}.items())
                        else:
                            nt = taken | {p}
                        ns = (p, ninv, nt, nev)
                        stale = min(1.0, (self.now - seen.get(p, 0)) / self.stale)
                        if ns not in dist and ds < self.horizon and not (self.think and len(dist) >= self.think):
                            dist[ns], first[ns] = d, fa
                            q.append(ns)
                    cand.append((fa, d, r, float(unsure), 0.0, stale, m, ig,
                                 nov, pm, t, raw, p[0], p[1]))
            A = np.array(cand, dtype=float).reshape(-1, 14)
        if len(A):
            feats = {"R": A[:, 2], "U": A[:, 3], "F": A[:, 4], "S": A[:, 5], "M": A[:, 6],
                     "I": A[:, 7], "N": A[:, 8], "P": A[:, 9],
                     "H": np.full(len(A), hunger), "Sat": np.full(len(A), 1.0 / hunger),
                     "D": np.full(len(A), min(1.0, (self.now - self.last_food) / 300))}
            far = self.discount ** A[:, 1]
            if self.hyper:                        # вблизи — как было, вдали — гипербола
                far = np.maximum(far, 1.0 / (1.0 + self.hyper * A[:, 1]))
            score = evaluate_formula(self.formula, feats, len(A)) * far
            i = int(np.argmax(score))
            if self.commit:
                # обязательство: держаться выбранной цели, пока она не стала заметно хуже
                # лучшей. Иначе ценность, зависящая от чётности шага прихода, качает агента
                # между двумя клетками сотни шагов
                # Цель отпускается, если не дойти: неудачная попытка пройти или срок вышел
                self.ttl -= 1
                if self.target is not None and tuple(pos) != self.target and self.ttl > 0:
                    mine = np.where((A[:, 12] == self.target[0]) & (A[:, 13] == self.target[1]))[0]
                    if len(mine):
                        j = mine[int(np.argmax(score[mine]))]
                        if score[j] > 0 and score[j] >= (1 - self.commit) * score[i]:
                            i = j
                new = (int(A[i, 12]), int(A[i, 13]))
                if new != self.target:
                    self.target, self.ttl = new, 2 * int(A[i, 1]) + 2
            if score[i] > 0:
                if A[i, 11] > 0:                  # план обещает узнать — запомнить сколько
                    self.promise[int(A[i, 10])] = float(A[i, 11])
                return int(A[i, 0])
        options = [a for a, (dx, dy) in enumerate(DIRS[:4])
                   if self._allowed(obs["view"].get((pos[0] + dx, pos[1] + dy), 1))]
        return self.rng.choice(options) if options else STAY

    def learn(self, obs, a, r, nobs, ev):
        if a == STAY:
            return
        d = DIRS[a]
        tgt = (obs["pos"][0] + d[0], obs["pos"][1] + d[1])
        t = obs["view"].get(tgt, 1)
        inv, ninv = obs["inventory"], nobs["inventory"]
        moved = nobs["pos"] != obs["pos"]
        if not moved:
            self.target = None                   # не пустило — обязательство снимается
        elif inv - ninv and ninv - inv:          # взял новое, старое ушло из рук: куда?
            self.drops[0 if nobs["view"].get(tgt) in inv - ninv else 1] += 1
        ctx = self._context(t)
        if self.compose:
            ctx["rare"] = frozenset(x for x, k in self.count.items() if 0 < k <= 2)
        self.n[t] += 1
        self.fresh[t] += 1
        self.rew[t] += r
        if r > 0:
            self.last_food = self.now
            self.reward_at[tgt] += 1
        self.harm[t] += ev["harm"]
        for i in ninv - inv:
            self.gain[t][i] += 1
        for i in inv - ninv:
            self.lose[t][i] += 1
        resets = self.pass_[t].resets
        self.pass_[t].learn(inv, moved, ctx, planned=self.promise.pop(t, None))
        if self.pass_[t].resets != resets:
            # удивление стёрло знание: мир, видимо, изменился — новизна клетки как у новой
            # (этот опыт — первый после сброса). Иначе после сброса клетка «изучена» по 70
            # прошлым попыткам, две неудачи — и агент бросал её навсегда
            self.fresh[t] = 1
        if moved:
            self.last_on[t] = self.now
            if self.grammar:                     # счёт: ещё один раз «t» после прохода каждого типа
                for x in self.count:
                    self.since[x][t] += 1
                self.since[t] = Counter()
            if t in self.doubted:
                self.doubted.discard(t)
                self.pass_[t].undoubt()
        self.streak[t] = 0 if moved else self.streak[t] + 1
        if not moved and self.doubt and self.max_wait and not self.pass_[t].timed:
            # с последнего сброса знаний (удивление стирает опыт) ни разу не пустила
            h = self.pass_[t].hist
            # и предметы не объясняют: с каждым известным предметом уже пробовал.
            # Неудачи считаются подряд и СКВОЗЬ сброс: иначе после сброса агент делал две
            # попытки, решал «закрыто навсегда» и больше не пробовал — до третьей, нужной
            # сомнению, не доходило (мир-загадка: 2000 шагов голода у двери)
            if (self.streak[t] >= self.doubt and h and not any(m for _, m, _ in h)
                    and all(any(i in inv for inv, _, _ in h) for i in self.items)
                    and self.count[t] <= 2):
                self.pass_[t].go_timed()
                self.doubted.add(t)
        for i in ninv - self.items:              # новый предмет — новые гипотезы для всех типов
            self.items.add(i)
            for pt in self.pass_.values():
                pt.add_item(i)
        if len(self.pass_[t].hyps) < len(self.items) + 1:   # новый тип: гипотезы о предметах
            for i in self.items:
                self.pass_[t].add_item(i)

    def explain(self, names):
        """Что агент понял о мире: строки человеческим языком."""
        out = []
        for t in sorted(self.pass_):
            line = f"{names[t]}: {self.pass_[t].describe(names)}"
            n = max(self.n[t], 1)
            if self.gain[t]:
                line += "; даёт в руки: " + ", ".join(names[i] for i, c in self.gain[t].items() if c / n > 0.3)
            if self.lose[t]:
                line += "; забирает: " + ", ".join(names[i] for i, c in self.lose[t].items() if c / n > 0.3)
            if self.rew[t]:
                line += f"; награда {self.rew[t] / n:.2f}"
            out.append(line)
        return out
